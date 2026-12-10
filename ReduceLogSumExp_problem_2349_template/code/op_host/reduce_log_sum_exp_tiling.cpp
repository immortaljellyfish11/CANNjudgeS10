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
    context->SetBlockDim(blockDim);

    // A single output means all non-unit input dimensions belong to the reduction.
    const bool parallel = tiling->outputCapacity == 1 && blockDim > 1;
    if (parallel) {
        OP_CHECK_IF(context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "failed to set batch schedule mode"), return ge::GRAPH_FAILED);
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        workspaceSizes[0] = platform.GetLibApiWorkSpaceSize() + 2 * blockDim * REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES;
    }

    uint64_t tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_FP32 : REDUCELOGSUMEXP_TPL_SCH_MODE_FP32;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_FP16 : REDUCELOGSUMEXP_TPL_SCH_MODE_FP16;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = parallel ? REDUCELOGSUMEXP_TPL_PARALLEL_BF16 : REDUCELOGSUMEXP_TPL_SCH_MODE_BF16;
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
