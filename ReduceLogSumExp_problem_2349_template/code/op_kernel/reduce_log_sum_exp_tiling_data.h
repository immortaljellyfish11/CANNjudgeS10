/*!
 * \file reduce_log_sum_exp_tiling_data.h
 * \brief ReduceLogSumExp tiling data
 */

#ifndef REDUCE_LOG_SUM_EXP_TILING_DATA_H
#define REDUCE_LOG_SUM_EXP_TILING_DATA_H

#include <cstdint>

constexpr int32_t REDUCE_LOG_SUM_EXP_MAX_RANK = 8;

struct ReduceLogSumExpTilingData {
    int64_t inputDims[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t inputStrides[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t outputDims[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t reduceDims[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t groupDims[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t outputCount = 0;
    int64_t reduceCount = 0;
    int64_t innerSize = 1;
    int64_t outerCount = 1;
    int64_t ubFactor = 1;
    int32_t rank = 0;
    int32_t lastAxisReduced = 0;
};

#endif // REDUCE_LOG_SUM_EXP_TILING_DATA_H