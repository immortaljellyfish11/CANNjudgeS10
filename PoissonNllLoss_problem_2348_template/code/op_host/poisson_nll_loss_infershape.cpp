/*!
 * \file poisson_nll_loss_infershape.cpp
 * \brief PoissonNllLoss 算子形状推导实现
 */

#include <cstring>

#include "register/op_impl_registry.h"
#include "exe_graph/runtime/infer_shape_context.h"

using namespace ge;

namespace ops {

static ge::graphStatus InferShapePoissonNllLoss(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    if (inputShape == nullptr || outputShape == nullptr) {
        return ge::GRAPH_FAILED;
    }

    const gert::RuntimeAttrs* attrs = context->GetAttrs();
    const char* reduction = attrs == nullptr ? nullptr : attrs->GetStr(3);
    if (reduction == nullptr || std::strcmp(reduction, "mean") == 0 ||
        std::strcmp(reduction, "sum") == 0) {
        outputShape->SetDimNum(1);
        outputShape->SetDim(0, 1);
        return ge::GRAPH_SUCCESS;
    }
    if (std::strcmp(reduction, "none") == 0) {
        *outputShape = *inputShape;
        return ge::GRAPH_SUCCESS;
    }
    return ge::GRAPH_FAILED;
}

IMPL_OP_INFERSHAPE(PoissonNllLoss).InferShape(InferShapePoissonNllLoss);

} // namespace ops
