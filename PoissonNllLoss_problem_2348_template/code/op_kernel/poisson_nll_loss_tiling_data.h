/*!
 * \file poisson_nll_loss_tiling_data.h
 * \brief PoissonNllLoss tiling data
 */

#ifndef _POISSONNLLLOSS_TILING_DATA_H_
#define _POISSONNLLLOSS_TILING_DATA_H_

#include <cstdint>

constexpr int32_t POISSON_FP32_REPEAT = 256 / sizeof(float);
constexpr int32_t POISSON_REDUCTION_NONE = 0;
constexpr int32_t POISSON_REDUCTION_SUM = 1;
constexpr int32_t POISSON_REDUCTION_MEAN = 2;
constexpr uint32_t POISSON_PARTIAL_SLOT_BYTES = 32;
constexpr int64_t POISSON_GROUP_TILES = 8;
constexpr int64_t POISSON_GROUP_LIMIT = POISSON_GROUP_TILES * POISSON_GROUP_TILES;
constexpr int32_t POISSON_PLAIN_TILES = 32;

struct PoissonNllLossTilingData {
    int64_t totalNum = 0;
    int32_t ubFactor = 1;
    int32_t logInput = 1;
    int32_t full = 0;
    int32_t reduction = POISSON_REDUCTION_MEAN;
    float eps = 1e-8f;
    int32_t noneDoubleBuffer = 0;
};

#endif
