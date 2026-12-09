/*!
 * \file reduce_log_sum_exp.h
 * \brief ReduceLogSumExp 算子 kernel 类定义
 */

#ifndef REDUCELOGSUMEXP_H
#define REDUCELOGSUMEXP_H

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "reduce_log_sum_exp_tiling_data.h"
#include "reduce_log_sum_exp_tiling_key.h"

namespace NsReduceLogSumExp {

using namespace AscendC;

constexpr int32_t BUFFER_NUM = 2;

template <typename T>
class ReduceLogSumExp {
public:
    __aicore__ inline ReduceLogSumExp(){};

    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y, const ReduceLogSumExpTilingData* tilingData);
    __aicore__ inline void Process();

private:
    __aicore__ inline void CopyIn(int64_t progress, int64_t currentNum);
    __aicore__ inline void CopyOut(int64_t progress, int64_t currentNum);
    __aicore__ inline void Compute(int64_t currentNum);

private:
    TPipe pipe;
    TQue<QuePosition::VECIN, BUFFER_NUM> inputQueueX;
    TQue<QuePosition::VECOUT, BUFFER_NUM> outputQueueY;

    GlobalTensor<T> inputGMX;
    GlobalTensor<T> outputGMY;

    int64_t blockLength_ = 0;
    int64_t ubLength_ = 0;
};

// TODO: 实现具体的 kernel 逻辑
template <typename T>
__aicore__ inline void ReduceLogSumExp<T>::Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y, const ReduceLogSumExpTilingData* tilingData)
{
    // TODO: 实现 Init 逻辑
}

template <typename T>
__aicore__ inline void ReduceLogSumExp<T>::CopyIn(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyIn 逻辑
}

template <typename T>
__aicore__ inline void ReduceLogSumExp<T>::Compute(int64_t currentNum)
{
    // TODO: 实现 Compute 逻辑
}

template <typename T>
__aicore__ inline void ReduceLogSumExp<T>::CopyOut(int64_t progress, int64_t currentNum)
{
    // TODO: 实现 CopyOut 逻辑
}

template <typename T>
__aicore__ inline void ReduceLogSumExp<T>::Process()
{
    // TODO: 实现 Process 逻辑
}

} // namespace NsReduceLogSumExp
#endif // REDUCELOGSUMEXP_H
