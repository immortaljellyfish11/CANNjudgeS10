/*!
 * \file poisson_nll_loss_tiling.cpp
 * \brief PoissonNllLoss tiling
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "register/op_def_registry.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/platform_util.h"

#include "../op_kernel/poisson_nll_loss_tiling_data.h"
#include "../op_kernel/poisson_nll_loss_tiling_key.h"

namespace optiling {

// The 32 KiB reserve includes up to 1 KiB for one FP32 magnitude per 64 lanes.
constexpr int64_t kReserveUbBytes = 32 * 1024;
constexpr int64_t kMinUbFactor = 256;
constexpr int64_t kMaxUbFactor = 16384;
constexpr int64_t kVectorAlign = 64;
// Balance per-core work (N / blocks) against the cost of scheduling more blocks.
constexpr int64_t kElementwiseGrain = 1024;
constexpr int64_t kReductionGrain = 512;

static ge::graphStatus GetPlatformInfo(gert::TilingContext* context, uint64_t& ubSize, uint32_t& aivCores)
{
    fe::PlatFormInfos* platformInfo = context->GetPlatformInfo();
    OP_CHECK_NULL_WITH_CONTEXT(context, platformInfo);
    platform_ascendc::PlatformAscendC ascendPlatform(platformInfo);
    aivCores = static_cast<uint32_t>(ascendPlatform.GetCoreNumAiv());
    ascendPlatform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubSize);
    OP_CHECK_IF(aivCores == 0, OP_LOGE(context, "AIV core count is zero"), return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        ubSize <= static_cast<uint64_t>(kReserveUbBytes),
        OP_LOGE(context, "UB size is too small"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

static bool MultiplyChecked(int64_t lhs, int64_t rhs, int64_t& result)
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

static int64_t AlignDown(int64_t value, int64_t align)
{
    return value / align * align;
}

static int32_t ParseReduction(const char* reduction)
{
    if (reduction == nullptr || std::strcmp(reduction, "mean") == 0) {
        return POISSON_REDUCTION_MEAN;
    }
    if (std::strcmp(reduction, "sum") == 0) {
        return POISSON_REDUCTION_SUM;
    }
    if (std::strcmp(reduction, "none") == 0) {
        return POISSON_REDUCTION_NONE;
    }
    return -1;
}

static uint32_t ChooseBlockDim(
    int64_t totalNum, int32_t reduction, bool full, int64_t ubFactor, uint32_t aivCores)
{
    const bool isNone = reduction == POISSON_REDUCTION_NONE;
    const int64_t singleCoreLimit = full ? ubFactor : 2 * ubFactor;
    if (!isNone && totalNum <= singleCoreLimit) {
        return 1;
    }
    const int64_t grain = (isNone ? kElementwiseGrain : kReductionGrain) / (full ? 2 : 1);
    const int64_t balanced = static_cast<int64_t>(std::ceil(std::sqrt(static_cast<double>(totalNum) / grain)));
    const int64_t tiles = (totalNum + ubFactor - 1) / ubFactor;
    return static_cast<uint32_t>(std::min<int64_t>(aivCores, std::max(tiles, balanced)));
}

static ge::graphStatus PoissonNllLossTilingFunc(gert::TilingContext* context)
{
    uint64_t ubSize = 0;
    uint32_t aivCores = 0;
    OP_CHECK_IF(
        GetPlatformInfo(context, ubSize, aivCores) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to get platform info"),
        return ge::GRAPH_FAILED);

    const gert::StorageShape* inputStorage = context->GetInputShape(0);
    const gert::StorageShape* targetStorage = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputStorage);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetStorage);
    const gert::Shape& inputShape = inputStorage->GetOriginShape();
    const gert::Shape& targetShape = targetStorage->GetOriginShape();
    OP_CHECK_IF(
        !(inputShape == targetShape), OP_LOGE(context, "input_x and target shapes must be equal"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        inputShape.GetDimNum() > 8, OP_LOGE(context, "input rank must be at most 8"),
        return ge::GRAPH_FAILED);

    int64_t totalNum = 1;
    for (size_t axis = 0; axis < inputShape.GetDimNum(); ++axis) {
        const int64_t dim = inputShape.GetDim(axis);
        OP_CHECK_IF(dim <= 0, OP_LOGE(context, "input dimensions must be positive"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            !MultiplyChecked(totalNum, dim, totalNum), OP_LOGE(context, "input element count overflow"),
            return ge::GRAPH_FAILED);
    }
    OP_CHECK_IF(
        totalNum < 1 || totalNum > (int64_t{1} << 31),
        OP_LOGE(context, "input element count is out of range"),
        return ge::GRAPH_FAILED);

    const gert::CompileTimeTensorDesc* inputDesc = context->GetInputDesc(0);
    const gert::CompileTimeTensorDesc* targetDesc = context->GetInputDesc(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputDesc);
    OP_CHECK_NULL_WITH_CONTEXT(context, targetDesc);
    const ge::DataType dataType = inputDesc->GetDataType();
    OP_CHECK_IF(
        dataType != targetDesc->GetDataType(),
        OP_LOGE(context, "input_x and target dtypes must be equal"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        dataType != ge::DT_FLOAT && dataType != ge::DT_FLOAT16,
        OP_LOGE(context, "only float32 and float16 are supported"),
        return ge::GRAPH_FAILED);

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    OP_CHECK_NULL_WITH_CONTEXT(context, attrs);
    const bool* logInputPtr = attrs->GetBool(0);
    const bool* fullPtr = attrs->GetBool(1);
    const float* epsPtr = attrs->GetFloat(2);
    const bool logInput = logInputPtr == nullptr ? true : *logInputPtr;
    const bool full = fullPtr == nullptr ? false : *fullPtr;
    const float eps = epsPtr == nullptr ? 1e-8f : *epsPtr;
    OP_CHECK_IF(
        eps < 0.0f || !std::isfinite(eps), OP_LOGE(context, "eps must be finite and nonnegative"),
        return ge::GRAPH_FAILED);
    const int32_t reduction = ParseReduction(attrs->GetStr(3));
    OP_CHECK_IF(
        reduction < 0, OP_LOGE(context, "reduction must be none, sum, or mean"),
        return ge::GRAPH_FAILED);

    PoissonNllLossTilingData* tiling = context->GetTilingData<PoissonNllLossTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    const bool isHalf = dataType == ge::DT_FLOAT16;
    const bool isNone = reduction == POISSON_REDUCTION_NONE;
    const int64_t bytesPerElement = (isHalf ? 21 : 17) + (isNone ? 0 : 8);
    const int64_t availableBytes = static_cast<int64_t>(ubSize) - kReserveUbBytes;
    int64_t ubFactor = std::min(kMaxUbFactor, AlignDown(availableBytes / bytesPerElement, kVectorAlign));
    OP_CHECK_IF(ubFactor < kMinUbFactor, OP_LOGE(context, "insufficient UB for a tile"), return ge::GRAPH_FAILED);
    const uint32_t blockDim = ChooseBlockDim(totalNum, reduction, full, ubFactor, aivCores);
    const bool parallelReduction = !isNone && blockDim > 1;
    bool doubleBuffer = false;
    if (isNone) {
        // Two input slots, plus a second output slot only for FP32.
        const int64_t doubleBytes = bytesPerElement + (isHalf ? 4 : 12);
        const int64_t doubleTile = std::min(kMaxUbFactor, AlignDown(availableBytes / doubleBytes, kVectorAlign));
        const int64_t alignment = isHalf ? 16 : 8;
        const int64_t minElements = AlignDown(totalNum / blockDim, alignment) - (alignment - 1);
        doubleBuffer = doubleTile >= kMinUbFactor && minElements > 2 * doubleTile;
        if (doubleBuffer) {
            ubFactor = doubleTile;
        }
    }
    ubFactor = std::min(ubFactor, AlignDown(totalNum + kVectorAlign - 1, kVectorAlign));
    OP_CHECK_IF(parallelReduction && 2 * blockDim * POISSON_PARTIAL_SLOT_BYTES > ubFactor * sizeof(float),
        OP_LOGE(context, "partial sums exceed UB staging space"), return ge::GRAPH_FAILED);

    tiling->totalNum = totalNum;
    tiling->ubFactor = static_cast<int32_t>(ubFactor);
    tiling->logInput = logInput ? 1 : 0;
    tiling->full = full ? 1 : 0;
    tiling->reduction = reduction;
    tiling->eps = eps;

    tiling->noneDoubleBuffer = doubleBuffer ? 1 : 0;
    context->SetBlockDim(blockDim);
    if (parallelReduction) {
        OP_CHECK_IF(
            context->SetScheduleMode(1) != ge::GRAPH_SUCCESS,
            OP_LOGE(context, "failed to set batch schedule mode"),
            return ge::GRAPH_FAILED);
    }

    size_t* workspaceSizes = context->GetWorkspaceSizes(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, workspaceSizes);
    workspaceSizes[0] = 0;
    if (parallelReduction) {
        platform_ascendc::PlatformAscendC platform(context->GetPlatformInfo());
        workspaceSizes[0] = platform.GetLibApiWorkSpaceSize() + 2 * blockDim * POISSON_PARTIAL_SLOT_BYTES;
    }

    uint64_t tilingKey;
    if (totalNum == 1 || (isNone && totalNum <= POISSON_FP32_REPEAT)) {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_TINY_HALF)
                           : GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_TINY_FLOAT);
    } else if (parallelReduction) {
        // GetRange partitions 16-element FP16 units. All cores must have
        // 33..64 tiles, including the last core after trimming its padding.
        constexpr int64_t unit = 32 / sizeof(uint16_t);
        const int64_t minimum = blockDim * (POISSON_PLAIN_TILES * ubFactor + unit) - (unit - 1);
        const int64_t maximum = blockDim * (POISSON_GROUP_LIMIT * ubFactor);
        if (isHalf && totalNum >= minimum && totalNum <= maximum) {
            tilingKey = GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_GROUPED_HALF);
        } else {
            tilingKey = isHalf ? GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_2)
                               : GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_3);
        }
    } else if (!isNone) {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_REDUCE_HALF)
                           : GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_REDUCE_FLOAT);
    } else {
        tilingKey = isHalf ? GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_0)
                           : GET_TPL_TILING_KEY(POISSONNLLLOSS_TPL_SCH_MODE_1);
    }
    context->SetTilingKey(tilingKey);
    return ge::GRAPH_SUCCESS;
}

static ge::graphStatus TilingParseForPoissonNllLoss([[maybe_unused]] gert::TilingParseContext* context)
{
    return ge::GRAPH_SUCCESS;
}

struct PoissonNllLossCompileInfo {};

IMPL_OP_OPTILING(PoissonNllLoss)
    .Tiling(PoissonNllLossTilingFunc)
    .TilingParse<PoissonNllLossCompileInfo>(TilingParseForPoissonNllLoss);

} // namespace optiling
