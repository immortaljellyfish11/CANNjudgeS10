#include "reduce_log_sum_exp.h"

template <uint32_t schMode>
__global__ __aicore__ void reduce_log_sum_exp(GM_ADDR x, GM_ADDR axes, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(ReduceLogSumExpTilingData);
    GET_TILING_DATA_WITH_STRUCT(ReduceLogSumExpTilingData, data, tiling);
    constexpr bool kParallel = schMode == REDUCELOGSUMEXP_TPL_PARALLEL_FP16 ||
        schMode == REDUCELOGSUMEXP_TPL_PARALLEL_FP32 || schMode == REDUCELOGSUMEXP_TPL_PARALLEL_BF16;
    constexpr bool kRows = schMode == REDUCELOGSUMEXP_TPL_ROWS_FP16 ||
        schMode == REDUCELOGSUMEXP_TPL_ROWS_FP32 || schMode == REDUCELOGSUMEXP_TPL_ROWS_BF16;
    constexpr bool kColumns = schMode == REDUCELOGSUMEXP_TPL_COLS_FP16 ||
        schMode == REDUCELOGSUMEXP_TPL_COLS_FP32 || schMode == REDUCELOGSUMEXP_TPL_COLS_BF16;
    constexpr bool kFloat = schMode == REDUCELOGSUMEXP_TPL_SCH_MODE_FP32 ||
        schMode == REDUCELOGSUMEXP_TPL_PARALLEL_FP32 ||
        schMode == REDUCELOGSUMEXP_TPL_ROWS_FP32 || schMode == REDUCELOGSUMEXP_TPL_COLS_FP32;
    constexpr bool kHalf = schMode == REDUCELOGSUMEXP_TPL_SCH_MODE_FP16 ||
        schMode == REDUCELOGSUMEXP_TPL_PARALLEL_FP16 ||
        schMode == REDUCELOGSUMEXP_TPL_ROWS_FP16 || schMode == REDUCELOGSUMEXP_TPL_COLS_FP16;
    using T = std::conditional_t<kFloat, float, std::conditional_t<kHalf, half, bfloat16_t>>;
    NsReduceLogSumExp::ReduceLogSumExp<T> op;
    op.template Init<kParallel || kRows || kColumns>(x, axes, y, &data);
    if constexpr (kColumns) {
        op.ProcessColumnSlices(axes, workspace);
    } else if constexpr (kRows) {
        op.ProcessRows(axes, workspace);
    } else if constexpr (kParallel) {
        op.ProcessParallel(axes, workspace);
    } else {
        op.Process();
    }
}
