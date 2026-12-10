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
#include "reduce_log_sum_exp_common.h"

namespace optiling {

using namespace ReduceLogSumExpCommon;

constexpr uint32_t kWorkspaceSize = 0;
constexpr int64_t kReserveUbBytes = 32 * 1024;
constexpr int64_t kMinUbFactor = 256;
constexpr int64_t kMaxUbFactor = 16384;
constexpr int64_t kVectorAlign = 64;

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

// Assign complete GM data blocks to cores and leave short vector spans intact.
static uint32_t ChooseBlockDim(const ReduceLogSumExpTilingData& t, int64_t typeSize, uint32_t aivCores)
{
    if (aivCores <= 1 || t.outputCount <= 16) return 1;
    constexpr int64_t kCopyBytesPerCore = 32 * 1024;
    constexpr int64_t kReductionElementsPerCore = 1024;
    constexpr int64_t kColumnElementsPerCore = 256;
    const int64_t gmBlockElements = 32 / typeSize;
    int64_t minOutputs;
    if (t.reduceCount == 1) {
        minOutputs = kCopyBytesPerCore / typeSize;
    } else {
        minOutputs = std::max(gmBlockElements, 1 + (kReductionElementsPerCore - 1) / t.reduceCount);
        if (!t.lastAxisReduced) minOutputs = std::max(minOutputs, kColumnElementsPerCore);
    }
    const int64_t usefulCores = std::max<int64_t>(1, t.outputCount / minOutputs);
    return static_cast<uint32_t>(std::min<int64_t>(aivCores, usefulCores));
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

    AxesInfo axesInfo;
    OP_CHECK_IF(
        ParseAxes(*inputShape, context->GetInputTensor(1), axesInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to parse axes"), return ge::GRAPH_FAILED);

    const gert::Tensor* axesTensor = context->GetInputTensor(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axesTensor);
    OP_CHECK_IF(
        axesTensor->GetShapeSize() != static_cast<int64_t>(axesInfo.axesSize),
        OP_LOGE(context, "axes shape size is inconsistent"), return ge::GRAPH_FAILED);

    ReduceLogSumExpTilingData* tiling = context->GetTilingData<ReduceLogSumExpTilingData>();
    OP_CHECK_NULL_WITH_CONTEXT(context, tiling);

    int64_t inputStrides[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t outputCount = 1;
    int64_t reduceCount = 1;
    for (int32_t axis = axesInfo.rank - 1; axis >= 0; --axis) {
        const int64_t dim = inputShape->GetDim(axis);
        OP_CHECK_IF(dim <= 0, OP_LOGE(context, "input dimensions must be positive"), return ge::GRAPH_FAILED);
        inputStrides[axis] = axis == axesInfo.rank - 1 ? 1 : inputStrides[axis + 1] * inputShape->GetDim(axis + 1);
        OP_CHECK_IF(inputStrides[axis] <= 0, OP_LOGE(context, "input stride overflow"), return ge::GRAPH_FAILED);

        tiling->inputDims[axis] = dim;
        tiling->inputStrides[axis] = inputStrides[axis];
        tiling->outputDims[axis] = axesInfo.reduced[axis] ? 1 : dim;
        tiling->reduceDims[axis] = axesInfo.reduced[axis] ? dim : 1;
        OP_CHECK_IF(
            !MultiplyChecked(outputCount, tiling->outputDims[axis], outputCount),
            OP_LOGE(context, "output size overflow"), return ge::GRAPH_FAILED);
        OP_CHECK_IF(
            !MultiplyChecked(reduceCount, tiling->reduceDims[axis], reduceCount),
            OP_LOGE(context, "reduction size overflow"), return ge::GRAPH_FAILED);
    }

    tiling->rank = axesInfo.rank;
    tiling->outputCount = outputCount;
    tiling->reduceCount = reduceCount;
    tiling->lastAxisReduced = axesInfo.rank > 0 && axesInfo.reduced[axesInfo.rank - 1] ? 1 : 0;

    int32_t groupStart = axesInfo.rank;
    int64_t innerSize = 1;
    if (axesInfo.rank > 0) {
        groupStart = axesInfo.rank - 1;
        while (groupStart >= 0 && axesInfo.reduced[groupStart] == (tiling->lastAxisReduced != 0)) {
            innerSize *= inputShape->GetDim(groupStart);
            --groupStart;
        }
    }
    tiling->innerSize = innerSize;

    int64_t outerCount = 1;
    for (int32_t axis = 0; axis < axesInfo.rank; ++axis) {
        const bool inOuterGroup = axis <= groupStart &&
            axesInfo.reduced[axis] == (tiling->lastAxisReduced != 0);
        tiling->groupDims[axis] = inOuterGroup ? inputShape->GetDim(axis) : 1;
        OP_CHECK_IF(
            !MultiplyChecked(outerCount, tiling->groupDims[axis], outerCount),
            OP_LOGE(context, "group size overflow"), return ge::GRAPH_FAILED);
    }
    tiling->outerCount = outerCount;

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
    context->SetBlockDim(ChooseBlockDim(*tiling, typeSize, aivCores));

    uint64_t tilingKey = REDUCELOGSUMEXP_TPL_SCH_MODE_FP32;
    if (dataType == ge::DT_FLOAT16) {
        tilingKey = REDUCELOGSUMEXP_TPL_SCH_MODE_FP16;
    } else if (dataType == ge::DT_BF16) {
        tilingKey = REDUCELOGSUMEXP_TPL_SCH_MODE_BF16;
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
    .TilingParse<ReduceLogSumExpCompileInfo>(TilingParseForReduceLogSumExp)
    .TilingInputsDataDependency({1});

} // namespace optiling