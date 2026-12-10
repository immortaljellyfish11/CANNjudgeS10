#include "mish.h"
#include "kernel_tiling/kernel_tiling.h"
#include "mish_tiling_key.h"

template <uint32_t schMode>
__global__ __aicore__ void mish(GM_ADDR x, GM_ADDR y, GM_ADDR workspace, GM_ADDR tiling)
{
    REGISTER_TILING_DEFAULT(MishTilingData);
    GET_TILING_DATA_WITH_STRUCT(MishTilingData, data, tiling);
    if constexpr (schMode == MISH_FP16) {
        NsMish::Mish<half> op;
        op.Run(x, y, data);
    } else if constexpr (schMode == MISH_BF16) {
        NsMish::Mish<bfloat16_t> op;
        op.Run(x, y, data);
    } else {
        NsMish::Mish<float> op;
        op.Run(x, y, data);
    }
}
