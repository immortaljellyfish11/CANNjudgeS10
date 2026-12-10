/*!
 * \file reduce_log_sum_exp_infershape.cpp
 * \brief ReduceLogSumExp shape inference
 */

#include "register/op_impl_registry.h"

#include "exe_graph/runtime/infer_shape_context.h"
#include "op_common/log/log.h"
#include "../op_kernel/reduce_log_sum_exp_tiling_data.h"

namespace ops {

static ge::graphStatus InferShapeReduceLogSumExp(gert::InferShapeContext* context)
{
    const gert::Shape* inputShape = context->GetInputShape(0);
    gert::Shape* outputShape = context->GetOutputShape(0);
    OP_CHECK_NULL_WITH_CONTEXT(context, inputShape);
    OP_CHECK_NULL_WITH_CONTEXT(context, outputShape);

    const gert::Shape* axes = context->GetInputShape(1);
    OP_CHECK_NULL_WITH_CONTEXT(context, axes);
    const int64_t rank = static_cast<int64_t>(inputShape->GetDimNum());
    if (rank == 1 && inputShape->GetDim(0) == -2) {
        *outputShape = *inputShape;
        return ge::GRAPH_SUCCESS;
    }
    const int64_t count = axes->GetShapeSize();
    const auto* attrs = context->GetAttrs();
    const bool* keepAttr = attrs && attrs->GetAttrNum() ? attrs->GetBool(0) : nullptr;
    const bool keep = keepAttr && *keepAttr;
    if (rank > REDUCE_LOG_SUM_EXP_MAX_RANK || count > rank || (rank > 0 && count == 0)) return ge::GRAPH_FAILED;
    if (count < 0 && !keep) {
        outputShape->SetDimNum(1);
        outputShape->SetDim(0, -2);
        return ge::GRAPH_SUCCESS;
    }
    const int64_t outRank = keep ? rank : rank - count;
    outputShape->SetDimNum(outRank);
    for (int64_t i = 0; i < outRank; ++i) {
        int64_t dim = -1;
        if (keep && (count == rank || inputShape->GetDim(i) == 1)) dim = 1;
        if (!keep) {
            // The i-th retained dimension can originate at positions i through i + count.
            dim = inputShape->GetDim(i);
            for (int64_t j = i + 1; j <= i + count; ++j) {
                if (inputShape->GetDim(j) != dim) dim = -1;
            }
        }
        outputShape->SetDim(i, dim);
    }
    return ge::GRAPH_SUCCESS;
}

IMPL_OP_INFERSHAPE(ReduceLogSumExp).InferShape(InferShapeReduceLogSumExp);

} // namespace ops
