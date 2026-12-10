/*!
 * \file reduce_log_sum_exp_tiling.cpp
 * \brief ReduceLogSumExp tiling
 */

#include <algorithm>
#include <cstdint>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/reduce_log_sum_exp_tiling_data.h"
#include "../op_kernel/reduce_log_sum_exp_tiling_key.h"
#include "exe_graph/runtime/tiling_context.h"

namespace optiling {

constexpr uint32_t kWorkspaceSize = 0;
constexpr int64_t kReserveUbBytes = 32 * 1024;
constexpr int64_t kMinUbFactor = 256;
constexpr int64_t kMaxUbFactor = 16384;
constexpr int64_t kVectorAlign = 64;
constexpr int64_t kParallelElementsPerCore = 4096;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint32_t& aivCores)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendPlatform(platformInfo);
    aivCores = ascendPlatform.GetCoreNumAiv();
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(ubSize <= static_cast<uint64_t>(kReserveUbBytes), OP_LOGE(context, "UB size is too small"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool MultiplyChecked(const int64_t lhs, const int64_t rhs, int64_t& result)
{
    if (lhs == 0 || rhs == 0) {
        result = 0;
        return true;
    }
    if (lhs > std::numeric_limits<int64_t>::max() / rhs) {
        return false;
    }
    result = lhs * rhs;
    return true;
}

static int64_t AlignDown(const int64_t value, const int64_t align)
{
    return value / align * align;
}

// Estimate the serial work removed from the busiest core. Costs are
// calibrated in input elements on A2 so all terms share the same units.
static bool ShouldSplitRows(int64_t rows, int64_t width, int64_t typeSize, uint32_t baseCores, int64_t rowCores)
{
    constexpr int64_t mergeCost = 13 * 1024;
    constexpr int64_t extraCoreCost = 512;
    constexpr int64_t rowSetupCost = 1024;
    const int64_t alignment = 32 / typeSize;
    // Eligible inputs have enough work to launch one core per full output
    // block. The final core also owns all remaining unaligned rows.
    const int64_t peakRows = rows < alignment ? rows : alignment + rows % alignment;
    const int64_t savedRows = peakRows - (1 + (rows - 1) / rowCores);
    const int64_t required = mergeCost + (rowCores - baseCores) * extraCoreCost - savedRows * rowSetupCost;
    return savedRows * width >= required;
}

static ge::graphStatus ReduceLogSumExpTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    uint32_t aivCores = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, aivCores) != ge::GRAPH_SUCCESS, OP_LOGE(context, "failed to get platform info"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputStorageShape = context->GetInputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorageShape);
    const gert::Shape* inputShape = &inputStorageShape->GetOriginShape();
    const gert::StorageShape* axesStorageShape = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesStorageShape);

    const auto rank = inputShape->GetDimNum();
    const int64_t axesSize = axesStorageShape->GetOriginShape().GetShapeSize();
    OP_CHECK_IF(rank > REDUCE_LOG_SUM_EXP_MAX_RANK || axesSize < 0 || axesSize > static_cast<int64_t>(rank) ||
        (rank > 0 && axesSize == 0), OP_LOGE(context, "invalid input rank or axes length"),
        return ge::GRAPH_FAILED);
    ReduceLogSumExpTilingData* tiling = context->GetTilingData<ReduceLogSumExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);
    tiling->rank = static_cast<int32_t>(rank);
    tiling->axesSize = static_cast<int32_t>(axesSize);
    tiling->aivCores = std::max(1U, aivCores);
    int64_t stride = 1;
    int64_t bound = 1;
    for (int32_t axis = tiling->rank - 1; axis >= 0; --axis) {
        const int64_t dim = inputShape->GetDim(axis);
        OP_CHECK_IF(dim < 0 || !MultiplyChecked(bound, std::max<int64_t>(dim, 1), bound),
            OP_LOGE(context, "invalid concrete input shape"), return ge::GRAPH_FAILED);
        tiling->inputDims[axis] = dim;
        tiling->inputStrides[axis] = stride;
        stride *= dim;
    }
    tiling->inputCount = stride;
    const gert::StorageShape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);
    tiling->outputCapacity = outputShape->GetStorageShape().GetShapeSize();
    OP_CHECK_IF(tiling->outputCapacity < 0 || tiling->outputCapacity > bound,
        OP_LOGE(context, "invalid output size"), return ge::GRAPH_FAILED);

    const ge::DataType dataType = context->GetInputDesc(0)->GetDataType();
    const int64_t typeSize = static_cast<int64_t>(ge::GetSizeInBytes(1, dataType));
    const int64_t availableBytes = static_cast<int64_t>(ubSize) - kReserveUbBytes;
    const int64_t bytesPerElement = 2 * typeSize + 5 * sizeof(float);
    tiling->ubFactor = AlignDown(availableBytes / bytesPerElement, kVectorAlign);
    tiling->ubFactor = std::max(kMinUbFactor, std::min(kMaxUbFactor, tiling->ubFactor));
    OP_CHECK_IF(
        tiling->ubFactor > std::numeric_limits<int32_t>::max(),
        OP_LOGE(context, "UB factor exceeds vector API count"), return ge::GRAPH_FAILED);

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = kWorkspaceSize;
    // Limit launches for short inputs. The kernel partitions the actual output by whole GM blocks.
    const int64_t workCores = std::max<int64_t>(1, tiling->inputCount / 1024);
    const int64_t outCores = std::max<int64_t>(1, tiling->outputCapacity / (32 / typeSize));
    uint32_t blockDim = static_cast<uint32_t>(
        std::min<int64_t>(tiling->aivCores, std::min(workCores, outCores)));
    constexpr int64_t slotElements = REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES / sizeof(float);
    if (tiling->outputCapacity == 1 && tiling->inputCount > 4 * tiling->ubFactor) {
        const int64_t usefulCores = 1 + (tiling->inputCount - 1) / kParallelElementsPerCore;
        blockDim = static_cast<uint32_t>(
            std::min<int64_t>({tiling->aivCores, usefulCores, tiling->ubFactor / slotElements}));
    }
    // A dimension larger than the output cannot be retained. When the
    // preceding dimensions already account for every output, each row is
    // independent, even though axes is a runtime tensor.
    const int64_t outputs = tiling->outputCapacity;
    const int64_t rowWidth = rank == 0 ? 1 : tiling->inputDims[rank - 1];
    const int64_t rowCores = std::min<int64_t>(outputs, tiling->aivCores);
    const bool splitRows = rowCores > blockDim && rowWidth >= 2048 && rowWidth > outputs &&
        tiling->inputCount / rowWidth == outputs && outputs <= tiling->ubFactor / slotElements &&
        REDUCE_LOG_SUM_EXP_ROW_SCRATCH + (1 + (outputs - 1) / rowCores) * slotElements <= tiling->ubFactor &&
        ShouldSplitRows(outputs, rowWidth, typeSize, blockDim, rowCores);
    if (splitRows) blockDim = static_cast<uint32_t>(rowCores);
    // With one axis and unequal dimensions, a matrix retaining its width
    // necessarily reduces across rows. Bound both the local tile and the
    // packed FP32 states read by the merging core before enabling this path.
    const int64_t cores = tiling->aivCores;
    // A whole DMA block per row makes the original column partition
    // cheaper. Amortize the barrier over more rows in that case.
    const int64_t elementsPerBlock = 32 / typeSize;
    const int64_t minRowsPerCore = outputs <= elementsPerBlock ? 128 :
        (outputs % elementsPerBlock == 0 ? 64 : 24);
    bool splitColumns = false;
    int64_t statePitch = 0;
    if (rank == 2 && axesSize == 1 && outputs == rowWidth && outputs > 1 &&
        outputs <= tiling->ubFactor / cores && tiling->inputDims[0] > outputs &&
        tiling->inputDims[0] >= minRowsPerCore * cores && blockDim < cores) {
        // Long streams keep the sum and a fixed shift in two aligned
        // segments. The cross-core planes still hold only the max and sum.
        statePitch = (outputs + slotElements - 1) / slotElements * slotElements;
        splitColumns = statePitch * cores <= tiling->ubFactor && 2 * statePitch <= tiling->ubFactor;
        if (splitColumns) blockDim = tiling->aivCores;
    }
    context->SetBlockDim(blockDim);
    const bool parallel = splitColumns || splitRows || (outputs == 1 && blockDim > 1);
    if (parallel) {
        OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "failed to set batch schedule mode"), return ge::GRAPH_FAILED);
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        const uint32_t planes = splitRows ? 1 : 2;
        const int64_t slotBytes = splitColumns ? statePitch * sizeof(float) : REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES;
        const int64_t slots = splitRows ? outputs : blockDim;
        workspaceSizes[0] = platform.GetLibApiWorkSpaceSize() + planes * slots * slotBytes;
    }

    uint64_t tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_FP32 : REDUCELOGSUMEXP_TPL_SCH_MODE_FP32;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_FP16 : REDUCELOGSUMEXP_TPL_SCH_MODE_FP16;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_BF16 : REDUCELOGSUMEXP_TPL_SCH_MODE_BF16;
    }
    if (splitRows) {
        tilingKey = REDUCELOGSUMEXP_TPL_ROWS_FP32;
        if (dataType == ge::DT_FLOAT16) tilingKey = REDUCELOGSUMEXP_TPL_ROWS_FP16;
        if (dataType == ge::DT_BF16) tilingKey = REDUCELOGSUMEXP_TPL_ROWS_BF16;
    }
    if (splitColumns) {
        tilingKey = REDUCELOGSUMEXP_TPL_COLS_FP32;
        if (dataType == ge::DT_FLOAT16) tilingKey = REDUCELOGSUMEXP_TPL_COLS_FP16;
        if (dataType == ge::DT_BF16) tilingKey = REDUCELOGSUMEXP_TPL_COLS_BF16;
    }
    context->SetTilingKey(GET_TPL_TILING_KEY(tilingKey));
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForReduceLogSumExp([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct ReduceLogSumExpCompileInfo {};

IMPL_OP_OPTILING(ReduceLogSumExp)
    .Tiling(ReduceLogSumExpTilingFunc)
    .TilingParse<ReduceLogSumExpCompileInfo>(TilingParseForReduceLogSumExp);

} // namespace optiling
