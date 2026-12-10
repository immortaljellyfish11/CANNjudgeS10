#ifndef REDUCE_LOG_SUM_EXP_COMMON_H
#define REDUCE_LOG_SUM_EXP_COMMON_H

#include <cstddef>
#include <cstdint>

#include "exe_graph/runtime/infer_shape_context.h"
#include "exe_graph/runtime/shape.h"
#include "exe_graph/runtime/tensor.h"
#include "exe_graph/runtime/tiling_context.h"
#include "op_common/log/log.h"
#include "op_common/op_host/util/shape_util.h"

namespace ReduceLogSumExpCommon {

constexpr int32_t kMaxRank = 8;

struct AxesInfo {
    int32_t rank = 0;
    int32_t axesSize = 0;
    bool reduced[kMaxRank] = {false};
};

template <typename Context>
inline bool GetKeepDims(const Context* context)
{
    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    if (attrs == nullptr || attrs->GetAttrNum() == 0) {
        return false;
    }
    const bool* keepDims = attrs->GetBool(0);
    return keepDims != nullptr && *keepDims;
}

inline ge::graphStatus ParseAxes(const gert::Shape& inputShape, const gert::Tensor* axesTensor, AxesInfo& axesInfo)
{
    axesInfo = AxesInfo{};
    axesInfo.rank = static_cast<int32_t>(inputShape.GetDimNum());
    if (axesInfo.rank > kMaxRank) {
        OP_LOGE("ReduceLogSumExp", "input rank exceeds the supported rank");
        return ge::GRAPH_FAILED;
    }
    if (axesTensor == nullptr) {
        OP_LOGE("ReduceLogSumExp", "axes tensor is unavailable");
        return ge::GRAPH_FAILED;
    }

    const int64_t axesNum = axesTensor->GetShapeSize();
    if (axesNum < 0 || axesNum > axesInfo.rank) {
        OP_LOGE("ReduceLogSumExp", "axes size is invalid");
        return ge::GRAPH_FAILED;
    }
    axesInfo.axesSize = static_cast<int32_t>(axesNum);

    if (axesInfo.rank == 0) {
        if (axesInfo.axesSize != 0) {
            OP_LOGE("ReduceLogSumExp", "rank zero input requires empty axes");
            return ge::GRAPH_FAILED;
        }
        return ge::GRAPH_SUCCESS;
    }
    if (axesInfo.axesSize == 0) {
        OP_LOGE("ReduceLogSumExp", "non-scalar input requires at least one reduction axis");
        return ge::GRAPH_FAILED;
    }

    int64_t values[kMaxRank] = {};
    if (axesTensor->GetPlacement() == gert::kOnDeviceHbm ||
        axesTensor->GetPlacement() == gert::kOnDeviceP2p) {
        OP_LOGE("ReduceLogSumExp", "axes values must be available in host memory");
        return ge::GRAPH_FAILED;
    }
    if (axesTensor->GetDataType() == ge::DT_INT32) {
        const int32_t* data = axesTensor->GetData<int32_t>();
        if (data == nullptr) return ge::GRAPH_FAILED;
        for (int32_t i = 0; i < axesInfo.axesSize; ++i) values[i] = data[i];
    } else if (axesTensor->GetDataType() == ge::DT_INT64) {
        const int64_t* data = axesTensor->GetData<int64_t>();
        if (data == nullptr) return ge::GRAPH_FAILED;
        for (int32_t i = 0; i < axesInfo.axesSize; ++i) values[i] = data[i];
    } else {
        return ge::GRAPH_FAILED;
    }
    for (int32_t index = 0; index < axesInfo.axesSize; ++index) {
        int64_t axis = values[index];
        if (axis < -axesInfo.rank || axis >= axesInfo.rank) {
            OP_LOGE("ReduceLogSumExp", "axis is out of range");
            return ge::GRAPH_FAILED;
        }
        if (axis < 0) {
            axis += axesInfo.rank;
        }
        if (axesInfo.reduced[axis]) {
            OP_LOGE("ReduceLogSumExp", "axes contains a duplicate axis");
            return ge::GRAPH_FAILED;
        }
        axesInfo.reduced[axis] = true;
    }
    return ge::GRAPH_SUCCESS;
}

inline ge::graphStatus BuildOutputShape(
    const gert::Shape& inputShape, const AxesInfo& axesInfo, const bool keepDims, gert::Shape& outputShape)
{
    if (axesInfo.rank == 0) {
        outputShape.SetScalar();
        return ge::GRAPH_SUCCESS;
    }
    if (keepDims) {
        outputShape = inputShape;
        for (int32_t axis = 0; axis < axesInfo.rank; ++axis) {
            if (axesInfo.reduced[axis]) {
                outputShape.SetDim(axis, 1);
            }
        }
        return ge::GRAPH_SUCCESS;
    }

    outputShape.SetDimNum(0);
    for (int32_t axis = 0; axis < axesInfo.rank; ++axis) {
        if (!axesInfo.reduced[axis]) {
            outputShape.AppendDim(inputShape.GetDim(axis));
        }
    }
    return ge::GRAPH_SUCCESS;
}

} // namespace ReduceLogSumExpCommon

#endif // REDUCE_LOG_SUM_EXP_COMMON_H