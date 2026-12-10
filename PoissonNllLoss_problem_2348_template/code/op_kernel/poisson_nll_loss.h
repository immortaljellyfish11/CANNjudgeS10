/*!
 * \file poisson_nll_loss.h
 * \brief PoissonNllLoss Ascend C kernel
 */

#ifndef POISSONNLLLOSS_H
#define POISSONNLLLOSS_H

#include <type_traits>

#include "kernel_operator.h"
#include "kernel_tiling/kernel_tiling.h"
#include "poisson_nll_loss_tiling_data.h"
#include "poisson_nll_loss_tiling_key.h"

namespace NsPoissonNllLoss {

using namespace AscendC;

constexpr float kOne = 1.0f;
constexpr float kHalf = 0.5f;
constexpr float kTwoPi = 6.2831853071795864769f;
constexpr float kFloatMax = 3.4028234663852886e38f;

template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
class PoissonNllLoss {
public:
    __aicore__ inline PoissonNllLoss() = default;

    __aicore__ inline void Init(
        GM_ADDR inputX, GM_ADDR target, GM_ADDR loss,
        const PoissonNllLossTilingData* tilingData)
    {
        tiling_ = tilingData;
        inputX_.SetGlobalBuffer((__gm__ T*)inputX);
        target_.SetGlobalBuffer((__gm__ T*)target);
        output_.SetGlobalBuffer((__gm__ T*)loss);

        const uint32_t n = static_cast<uint32_t>(tiling_->ubFactor);
        pipe_.InitBuffer(rawXBuffer_, n * sizeof(T));
        pipe_.InitBuffer(rawTargetBuffer_, n * sizeof(T));
        pipe_.InitBuffer(rawOutputBuffer_, n * sizeof(T));
        pipe_.InitBuffer(floatBuffer_, 4 * n * sizeof(float));
        pipe_.InitBuffer(maskBuffer_, n);

        rawX_ = rawXBuffer_.Get<T>();
        rawTarget_ = rawTargetBuffer_.Get<T>();
        rawOutput_ = rawOutputBuffer_.Get<T>();
        x_ = floatBuffer_.Get<float>();
        targetValue_ = x_[n];
        work_ = x_[2 * n];
        temp_ = x_[3 * n];
        mask_ = maskBuffer_.Get<uint8_t>();
    }

    __aicore__ inline void Process()
    {
        int64_t begin = 0;
        int64_t end = 0;
        GetRange(begin, end);

        if (tiling_->reduction == POISSON_REDUCTION_NONE) {
            for (int64_t offset = begin; offset < end; offset += tiling_->ubFactor) {
                const int32_t count = TileCount(end - offset);
                LoadTile(offset, count);
                ComputeTile(count);
                StoreTile(offset, work_, count);
            }
            return;
        }

        float localSum = 0.0f;
        float localCompensation = 0.0f;
        for (int64_t offset = begin; offset < end; offset += tiling_->ubFactor) {
            const int32_t count = TileCount(end - offset);
            LoadTile(offset, count);
            ComputeTile(count);
            const float tileSum = ReduceTile(count);
            KahanAdd(localSum, localCompensation, tileSum);
        }

        StoreReduction(localSum);
    }

private:
    __aicore__ inline DataCopyExtParams ByteParams(int32_t count, int64_t typeSize) const
    {
        return {1, static_cast<uint32_t>(count * typeSize), 0, 0, 0};
    }

    __aicore__ inline int32_t TileCount(int64_t remaining) const
    {
        return static_cast<int32_t>(remaining < tiling_->ubFactor ? remaining : tiling_->ubFactor);
    }

    __aicore__ inline void GetRange(int64_t& begin, int64_t& end) const
    {
        const int64_t alignment = 32 / static_cast<int64_t>(sizeof(T));
        const int64_t fullUnits = tiling_->totalNum / alignment;
        const int64_t tailElements = tiling_->totalNum % alignment;
        const int64_t parts = fullUnits + (tailElements == 0 ? 0 : 1);
        const int32_t blockIndex = static_cast<int32_t>(GetBlockIdx());
        const int32_t blockCount = static_cast<int32_t>(GetBlockNum());

        const int64_t beginPart = parts * blockIndex / blockCount;
        const int64_t endPart = parts * (blockIndex + 1) / blockCount;
        begin = beginPart * alignment;
        end = endPart * alignment;
        if (endPart == parts) {
            end = tiling_->totalNum;
        }
        if (end > tiling_->totalNum) {
            end = tiling_->totalNum;
        }
    }

    __aicore__ inline void LoadTile(int64_t offset, int32_t count)
    {
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(rawX_, inputX_[offset], ByteParams(count, sizeof(T)), DataCopyPadExtParams<T>{});
        DataCopyPad(rawTarget_, target_[offset], ByteParams(count, sizeof(T)), DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();

        if constexpr (std::is_same<T, float>::value) {
            Muls(x_, rawX_.template ReinterpretCast<float>(), kOne, count);
            Muls(targetValue_, rawTarget_.template ReinterpretCast<float>(), kOne, count);
        } else {
            Cast(x_, rawX_, RoundMode::CAST_NONE, count);
            Cast(targetValue_, rawTarget_, RoundMode::CAST_NONE, count);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void ComputeTile(int32_t count)
    {
        if (tiling_->logInput != 0) {
            Exp(work_, x_, count);
            PipeBarrier<PIPE_V>();
            Mul(temp_, targetValue_, x_, count);
            PipeBarrier<PIPE_V>();
            Sub(work_, work_, temp_, count);
            PipeBarrier<PIPE_V>();
        } else {
            Adds(temp_, x_, tiling_->eps, count);
            PipeBarrier<PIPE_V>();
            Ln(temp_, temp_, count);
            PipeBarrier<PIPE_V>();
            Mul(work_, targetValue_, temp_, count);
            PipeBarrier<PIPE_V>();
            Sub(work_, x_, work_, count);
            PipeBarrier<PIPE_V>();
        }

        if (tiling_->full == 0) {
            return;
        }

        Maxs(temp_, targetValue_, kOne, count);
        PipeBarrier<PIPE_V>();
        Ln(x_, temp_, count);
        PipeBarrier<PIPE_V>();
        Mul(x_, x_, targetValue_, count);
        PipeBarrier<PIPE_V>();
        Sub(x_, x_, targetValue_, count);
        PipeBarrier<PIPE_V>();
        Muls(temp_, temp_, kTwoPi, count);
        PipeBarrier<PIPE_V>();
        Ln(temp_, temp_, count);
        PipeBarrier<PIPE_V>();
        Muls(temp_, temp_, kHalf, count);
        PipeBarrier<PIPE_V>();
        Add(x_, x_, temp_, count);
        PipeBarrier<PIPE_V>();
        Compares(mask_, targetValue_, kOne, CMPMODE::GT, CompareCount(count));
        PipeBarrier<PIPE_V>();
        Duplicate(temp_, 0.0f, count);
        PipeBarrier<PIPE_V>();
        Select(targetValue_, mask_, x_, temp_, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        PipeBarrier<PIPE_V>();
        Add(work_, work_, targetValue_, count);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline int32_t CompareCount(int32_t count) const
    {
        return ((count + 63) / 64) * 64;
    }

    __aicore__ inline void StoreTile(int64_t offset, const LocalTensor<float>& values, int32_t count)
    {
        if constexpr (std::is_same<T, float>::value) {
            Muls(rawOutput_.template ReinterpretCast<float>(), values, kOne, count);
        } else {
            Cast(rawOutput_, values, RoundMode::CAST_RINT, count);
        }
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(output_[offset], rawOutput_, ByteParams(count, sizeof(T)));
        Fence<HardEvent::MTE3_V>();
    }

    __aicore__ inline float ReadScalar(const LocalTensor<float>& values)
    {
        Fence<HardEvent::V_S>();
        const float value = values.GetValue(0);
        Fence<HardEvent::S_V>();
        return value;
    }

    __aicore__ inline float ReduceTile(int32_t count)
    {
        ReduceSum(temp_, work_, x_, count);
        PipeBarrier<PIPE_V>();
        return ReadScalar(temp_);
    }

    __aicore__ inline void KahanAdd(float& sum, float& compensation, float value) const
    {
        const float adjusted = value - compensation;
        const float next = sum + adjusted;
        const float candidate = (next - sum) - adjusted;
        const bool candidateFinite = candidate >= -kFloatMax && candidate <= kFloatMax;
        compensation = candidateFinite ? candidate : 0.0f;
        sum = next;
    }

    __aicore__ inline void StoreReduction(float value)
    {
        if (tiling_->reduction == POISSON_REDUCTION_MEAN) {
            value /= static_cast<float>(tiling_->totalNum);
        }
        Duplicate(temp_, value, 1);
        PipeBarrier<PIPE_V>();
        StoreTile(0, temp_, 1);
    }

    const PoissonNllLossTilingData* tiling_ = nullptr;
    TPipe pipe_;
    TBuf<TPosition::VECCALC> rawXBuffer_;
    TBuf<TPosition::VECCALC> rawTargetBuffer_;
    TBuf<TPosition::VECCALC> rawOutputBuffer_;
    TBuf<TPosition::VECCALC> floatBuffer_;
    TBuf<TPosition::VECCALC> maskBuffer_;

    GlobalTensor<T> inputX_;
    GlobalTensor<T> target_;
    GlobalTensor<T> output_;

    LocalTensor<T> rawX_;
    LocalTensor<T> rawTarget_;
    LocalTensor<T> rawOutput_;
    LocalTensor<float> x_;
    LocalTensor<float> targetValue_;
    LocalTensor<float> work_;
    LocalTensor<float> temp_;
    LocalTensor<uint8_t> mask_;
};

} // namespace NsPoissonNllLoss

#endif
