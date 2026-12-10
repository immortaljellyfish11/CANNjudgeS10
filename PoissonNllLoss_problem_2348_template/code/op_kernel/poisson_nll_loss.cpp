/*!
 * \file poisson_nll_loss.cpp
 * \brief PoissonNllLoss kernel entry
 */

#include "poisson_nll_loss.h"

enum class PoissonNllLossTilingKey : uint32_t
{
    TILING_KEY_POISSONNLLLOSS_MODE_0 = 0,
    TILING_KEY_POISSONNLLLOSS_MODE_1 = 1,
};

template <uint32_t schMode>
__global__ __aicore__ void poisson_nll_loss(
    GM_ADDR input_x, GM_ADDR target, GM_ADDR loss, GM_ADDR workspace, GM_ADDR tiling)
{
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    REGISTER_TILING_DEFAULT(PoissonNllLossTilingData);
    GET_TILING_DATA_WITH_STRUCT(PoissonNllLossTilingData, tilingData, tiling);
    if constexpr (schMode ==
        static_cast<uint32_t>(PoissonNllLossTilingKey::TILING_KEY_POISSONNLLLOSS_MODE_0)) {
        if (tilingData.reduction == POISSON_REDUCTION_NONE) {
            NsPoissonNllLoss::PoissonNllLossStatic<half, false> op;
            op.Init(input_x, target, loss, &tilingData);
            op.Process();
        } else {
            NsPoissonNllLoss::PoissonNllLossStatic<half, true> op;
            op.Init(input_x, target, loss, &tilingData);
            op.Process();
        }
    }
    if constexpr (schMode ==
        static_cast<uint32_t>(PoissonNllLossTilingKey::TILING_KEY_POISSONNLLLOSS_MODE_1)) {
        if (tilingData.reduction == POISSON_REDUCTION_NONE) {
            NsPoissonNllLoss::PoissonNllLossStatic<float, false> op;
            op.Init(input_x, target, loss, &tilingData);
            op.Process();
        } else {
            NsPoissonNllLoss::PoissonNllLossStatic<float, true> op;
            op.Init(input_x, target, loss, &tilingData);
            op.Process();
        }
    }
}
