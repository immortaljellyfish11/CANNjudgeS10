/*!
 * \file reduce_log_sum_exp_tiling_data.h
 * \brief ReduceLogSumExp tiling data
 */

#ifndef REDUCE_LOG_SUM_EXP_TILING_DATA_H
#define REDUCE_LOG_SUM_EXP_TILING_DATA_H

#include <cstdint>

constexpr int32_t REDUCE_LOG_SUM_EXP_MAX_RANK = 8;
constexpr uint32_t REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES = 32;
constexpr int32_t REDUCE_LOG_SUM_EXP_MAX_DMA_ROWS = 4095;
constexpr int32_t REDUCE_LOG_SUM_EXP_MAX_STREAM_BATCHES = 32;
// TileReduce uses 512 first-level and eight second-level FP32 partials in b.
constexpr int32_t REDUCE_LOG_SUM_EXP_ROW_SCRATCH = 520;

struct ReduceLogSumExpTilingData {
    int64_t inputDims[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t inputStrides[REDUCE_LOG_SUM_EXP_MAX_RANK] = {0};
    int64_t inputCount = 0;
    int64_t outputCapacity = 0;
    int64_t ubFactor = 1;
    int32_t rank = 0;
    int32_t axesSize = 0;
    uint32_t aivCores = 1;
    uint32_t reserved = 0;
};

#endif // REDUCE_LOG_SUM_EXP_TILING_DATA_H
