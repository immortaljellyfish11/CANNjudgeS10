/*!
 * \file reduce_log_sum_exp_infershape.cpp
 * \brief ReduceLogSumExp shape inference
 */

#include "register/op_impl_registry.h"

#include "reduce_log_sum_exp_common.h"

using namespace ReduceLogSumExpCommon;

namespace ops {

static ge::graphStatus InferShapeReduceLogSumExp(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    AxesInfo axesInfo;
    OP_CHECK_IF(
        ParseAxes(*inputShape, context->GetInputTensor(1), axesInfo) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to parse axes"),
        return ge::GRAPH_FAILED);
    OP_CHECK_IF(
        BuildOutputShape(*inputShape, axesInfo, GetKeepDims(context), *outputShape) != ge::GRAPH_SUCCESS,
        OP_LOGE(context, "failed to build output shape"),
        return ge::GRAPH_FAILED);
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceLogSumExp).InferShape(InferShapeReduceLogSumExp).InputsDataDependency({1});

} // namespace ops