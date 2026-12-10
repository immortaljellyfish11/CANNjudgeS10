#include "reduce_log_sum_exp.h"

template <uint32_t schMode>
__global__ __aicore__ void reduce_log_sum_exp(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceLogSumExpTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceLogSumExpTilingData, data, tiling);
    using T = typename std::conditional<schMode == REDUCELOGSUMEXP_TPL_SCH_MODE_FP32, float,
        typename std::conditional<schMode == REDUCELOGSUMEXP_TPL_SCH_MODE_FP16, half, bfloat16_t>::type>::type;
    NsReduceLogSumExp::ReduceLogSumExp<T> op;
    op.Init(x, axes, y, &data);
    op.Process();
}
