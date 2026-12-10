/*!
 * \file poisson_nll_loss.cpp
 * \brief PoissonNllLoss kernel entry
 */

#include "poisson_nll_loss.h"
#include "poisson_nll_loss_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void poisson_nll_loss(
    GM_ADDR input_x, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(PoissonNllLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(PoissonNllLossTilingData, tilingData, tiling);
    constexpr bool kHalf = schMode == POISSONNLLLOSS_TPL_SCH_MODE_0 ||
                           schMode == POISSONNLLLOSS_TPL_SCH_MODE_2 ||
                           schMode == POISSONNLLLOSS_TPL_TINY_HALF ||
                           schMode == POISSONNLLLOSS_TPL_REDUCE_HALF;
    constexpr bool kParallelReduction = schMode == POISSONNLLLOSS_TPL_SCH_MODE_2 ||
                                        schMode == POISSONNLLLOSS_TPL_SCH_MODE_3;
    using T = std::conditional_t<kHalf, half, float>;
    if constexpr (schMode == POISSONNLLLOSS_TPL_TINY_HALF || schMode == POISSONNLLLOSS_TPL_TINY_FLOAT) {
        NsPoissonNllLoss::PoissonNllLossTiny<T> op;
        op.Run(input_x, target, loss, tilingData);
    } else if constexpr (schMode == POISSONNLLLOSS_TPL_GROUPED_HALF) {
        NsPoissonNllLoss::PoissonNllLossStatic<half, true, true, false, true> op;
        op.Init(input_x, target, loss, &tilingData, workspace);
        op.Process();
    } else if constexpr (kParallelReduction) {
        NsPoissonNllLoss::PoissonNllLossStatic<T, true, true> op;
        op.Init(input_x, target, loss, &tilingData, workspace);
        op.Process();
    } else if constexpr (schMode == POISSONNLLLOSS_TPL_REDUCE_HALF || schMode == POISSONNLLLOSS_TPL_REDUCE_FLOAT) {
        NsPoissonNllLoss::PoissonNllLossStatic<T, true> op;
        op.Init(input_x, target, loss, &tilingData);
        op.Process();
    } else if (tilingData.noneDoubleBuffer != 0) {
        NsPoissonNllLoss::PoissonNllLossStatic<T, false, false, true> op;
        op.Init(input_x, target, loss, &tilingData);
        op.Process();
    } else {
        NsPoissonNllLoss::PoissonNllLossStatic<T, false> op;
        op.Init(input_x, target, loss, &tilingData);
        op.Process();
    }
}
