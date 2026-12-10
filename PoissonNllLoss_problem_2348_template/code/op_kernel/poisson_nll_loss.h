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

// Store the sum and the sum of absolute values in separate, aligned planes.
__aicore__ inline uint32_t ExchangePartialSums(
    GM_ADDR workspace, const LocalTensor<float>& partial, const LocalTensor<float>& magnitude,
    const LocalTensor<float>& slot, const LocalTensor<float>& allSlots)
{
    constexpr uint32_t kSlotElements = POISSON_PARTIAL_SLOT_BYTES / sizeof(float);
    constexpr uint16_t kSyncFlag = 8;
    const uint32_t block = GetBlockIdx();
    const uint32_t plane = GetBlockNum() * kSlotElements;
    GlobalTensor<float> partials;
    partials.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));

    Duplicate(slot, 0.0f, 2 * kSlotElements);
    PipeBarrier<PIPE_V>();
    Adds(slot, partial, 0.0f, 1);
    Adds(slot[kSlotElements], magnitude, 0.0f, 1);
    Fence<HardEvent::V_MTE3>();
    DataCopy(partials[kSlotElements * block], slot, kSlotElements);
    DataCopy(partials[plane + kSlotElements * block], slot[kSlotElements], kSlotElements);
    PipeBarrier<PIPE_MTE3>();
    CrossCoreSetFlag<0, PIPE_MTE3>(kSyncFlag);
    CrossCoreWaitFlag<0, PIPE_S>(kSyncFlag);
    if (block != 0) {
        return 0;
    }
    Fence<HardEvent::S_MTE2>();
    DataCopy(allSlots, partials, 2 * plane);
    Fence<HardEvent::MTE2_V>();
    return plane;
}

template <typename T, bool kReduction, bool kParallelReduction = false, bool kDoubleBuffer = false>
class PoissonNllLossStatic {
public:
    __aicore__ inline PoissonNllLossStatic() = default;

    __aicore__ inline void Init(
        GM_ADDR inputX, GM_ADDR target, GM_ADDR loss,
        const PoissonNllLossTilingData* tilingData, GM_ADDR workspace = nullptr)
    {
        InitSocState();
        tiling_ = tilingData;
        workspace_ = workspace;
        inputX_.SetGlobalBuffer((__gm__ T*)inputX);
        target_.SetGlobalBuffer((__gm__ T*)target);
        output_.SetGlobalBuffer((__gm__ T*)loss);

        const uint32_t n = static_cast<uint32_t>(tiling_->ubFactor);
        LocalMemAllocator<Hardware::UB> allocator;
        constexpr uint32_t inputSlots = kDoubleBuffer ? 2 : 1;
        constexpr uint32_t outputSlots = kDoubleBuffer && std::is_same<T, float>::value ? 2 : 1;
        rawX_ = allocator.template Alloc<T>(inputSlots * n);
        rawTarget_ = allocator.template Alloc<T>(inputSlots * n);
        work_ = allocator.template Alloc<float>(outputSlots * n);
        temp_ = allocator.template Alloc<float>(n);
        mask_ = allocator.template Alloc<uint8_t>(n);

        if constexpr (std::is_same<T, float>::value) {
            x_ = rawX_.template ReinterpretCast<float>();
            targetValue_ = rawTarget_.template ReinterpretCast<float>();
        } else {
            x_ = allocator.template Alloc<float>(n);
            targetValue_ = allocator.template Alloc<float>(n);
        }
        if constexpr (kReduction) {
            accumulator_ = allocator.template Alloc<float>(n);
            compensation_ = allocator.template Alloc<float>(n);
            magnitude_ = allocator.template Alloc<float>((n + 511) / 512 * 8);
        }
    }

    __aicore__ inline void Process()
    {
        int64_t begin = 0;
        int64_t end = tiling_->totalNum;
        if (GetBlockNum() > 1) {
            GetRange(begin, end);
        }
        if constexpr (!kReduction) {
            if constexpr (kDoubleBuffer) {
                ProcessDoubleBuffered(begin, end);
            } else {
                for (int64_t offset = begin; offset < end; offset += tiling_->ubFactor) {
                    const int32_t count = TileCount(end - offset);
                    const bool hasPrevious = offset > begin;
                    const bool hasNext = offset + count < end;
                    LoadTile(offset, count, hasPrevious);
                    ComputeTile(count, x_, targetValue_, work_);
                    StoreTile(offset, count, rawTarget_, work_, EVENT_ID0);
                    if (hasNext) {
                        Fence<HardEvent::MTE3_V>();
                    }
                }
            }
            PipeBarrier<PIPE_ALL>();
            return;
        }

        const bool multipleTiles = end - begin > tiling_->ubFactor;
        const bool useCompensation = end - begin > 2 * tiling_->ubFactor;
        int32_t lastCount = 0;
        for (int64_t offset = begin; offset < end; offset += tiling_->ubFactor) {
            const int32_t count = TileCount(end - offset);
            const bool hasPrevious = offset > begin;
            LoadTile(offset, count, hasPrevious);
            ComputeTile(count, x_, targetValue_, work_);
            if (multipleTiles) {
                AccumulateMagnitude(count, hasPrevious);
                if (!hasPrevious) {
                    const auto spare = accumulator_;
                    accumulator_ = work_;
                    work_ = spare;
                    if (useCompensation) {
                        Duplicate(compensation_, 0.0f, count);
                    }
                } else if (useCompensation) {
                    AccumulateTile(count);
                } else {
                    Add(accumulator_, accumulator_, work_, count);
                }
            }
            lastCount = count;
        }
        if (useCompensation) {
            Sub(accumulator_, accumulator_, compensation_, tiling_->ubFactor);
        }
        const auto values = multipleTiles ? accumulator_ : work_;
        const uint32_t active = multipleTiles ? tiling_->ubFactor : lastCount;
        if (multipleTiles) {
            const auto scale = ReduceValues(magnitude_, (active + 63) / 64);
            Adds(targetValue_, scale, 0.0f, 1);
        } else {
            Abs(x_, values, active);
            const auto scale = ReduceValues(x_, active);
            Adds(targetValue_, scale, 0.0f, 1);
        }
        const auto sum = ReduceValues(values, active);
        Adds(work_, sum, 0.0f, 1);
        if constexpr (kParallelReduction) {
            const uint32_t plane = ExchangePartialSums(workspace_, work_, targetValue_, x_, work_);
            if (plane != 0) {
                const auto scale = ReduceValues(work_[plane], plane);
                Adds(targetValue_, scale, 0.0f, 1);
                FinishReduction(ReduceValues(work_, plane));
            }
        } else {
            FinishReduction(work_);
        }
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void ProcessDoubleBuffered(int64_t begin, int64_t end)
    {
        if (begin >= end) {
            return;
        }

        const int32_t tile = tiling_->ubFactor;
        CopyInputs(begin, TileCount(end - begin), rawX_, rawTarget_);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        event_t slot = EVENT_ID0;
        for (int64_t offset = begin; offset < end; offset += tile) {
            const int32_t count = TileCount(end - offset);
            const int32_t ubOffset = slot == EVENT_ID0 ? 0 : tile;
            const event_t nextSlot = slot == EVENT_ID0 ? EVENT_ID1 : EVENT_ID0;
            const int64_t nextOffset = offset + tile;
            if (nextOffset < end) {
                if (offset > begin) {
                    if constexpr (std::is_same<T, float>::value) {
                        WaitFlag<HardEvent::V_MTE2>(nextSlot);
                    } else {
                        // FP16 reuses the raw target for output after its input cast.
                        WaitFlag<HardEvent::MTE3_MTE2>(nextSlot);
                    }
                }
                const int32_t nextUbOffset = tile - ubOffset;
                CopyInputs(nextOffset, TileCount(end - nextOffset),
                    rawX_[nextUbOffset], rawTarget_[nextUbOffset]);
                SetFlag<HardEvent::MTE2_V>(nextSlot);
            }

            const auto rawX = rawX_[ubOffset];
            const auto rawTarget = rawTarget_[ubOffset];
            const bool reusedLater = nextOffset + tile < end;
            WaitFlag<HardEvent::MTE2_V>(slot);
            if constexpr (std::is_same<T, float>::value) {
                const auto work = work_[ubOffset];
                if (offset - begin >= 2 * tile) {
                    WaitFlag<HardEvent::MTE3_V>(slot);
                }
                ComputeTile(count, rawX, rawTarget, work);
                if (reusedLater) {
                    SetFlag<HardEvent::V_MTE2>(slot);
                }
                StoreTile(offset, count, rawTarget, work, slot);
                if (reusedLater) {
                    SetFlag<HardEvent::MTE3_V>(slot);
                }
            } else {
                Cast(x_, rawX, RoundMode::CAST_NONE, count);
                Cast(targetValue_, rawTarget, RoundMode::CAST_NONE, count);
                ComputeTile(count, x_, targetValue_, work_);
                StoreTile(offset, count, rawTarget, work_, slot);
                if (reusedLater) {
                    SetFlag<HardEvent::MTE3_MTE2>(slot);
                }
            }
            slot = nextSlot;
        }
    }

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

    __aicore__ inline void CopyInputs(
        int64_t offset, int32_t count, const LocalTensor<T>& rawX, const LocalTensor<T>& rawTarget)
    {
        const auto params = ByteParams(count, sizeof(T));
        DataCopyPad(rawX, inputX_[offset], params, DataCopyPadExtParams<T>{});
        DataCopyPad(rawTarget, target_[offset], params, DataCopyPadExtParams<T>{});
    }

    __aicore__ inline void LoadTile(int64_t offset, int32_t count, bool hasPrevious)
    {
        if (hasPrevious) {
            Fence<HardEvent::V_MTE2>();
        }
        CopyInputs(offset, count, rawX_, rawTarget_);
        Fence<HardEvent::MTE2_V>();

        if constexpr (!std::is_same<T, float>::value) {
            Cast(x_, rawX_, RoundMode::CAST_NONE, count);
            Cast(targetValue_, rawTarget_, RoundMode::CAST_NONE, count);
        }
    }

    __aicore__ inline void ComputeTile(
        int32_t count, const LocalTensor<float>& x, const LocalTensor<float>& targetValue,
        const LocalTensor<float>& work)
    {
        if (tiling_->logInput != 0) {
            Exp(work, x, count);
            Mul(temp_, targetValue, x, count);
            Sub(work, work, temp_, count);
        } else {
            Adds(temp_, x, tiling_->eps, count);
            Ln(temp_, temp_, count);
            Mul(work, targetValue, temp_, count);
            Sub(work, x, work, count);
        }

        if (tiling_->full == 0) {
            return;
        }

        Maxs(temp_, targetValue, kOne, count);
        Ln(temp_, temp_, count);
        Mul(x, temp_, targetValue, count);
        Sub(x, x, targetValue, count);
        Muls(temp_, targetValue, kTwoPi, count);
        Ln(temp_, temp_, count);
        Muls(temp_, temp_, kHalf, count);
        Add(x, x, temp_, count);
        Compares(mask_, targetValue, kOne, CMPMODE::GT, CompareCount(count));
        Duplicate(temp_, 0.0f, count);
        Select(targetValue, mask_, x, temp_, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        Add(work, work, targetValue, count);
    }

    __aicore__ inline int32_t CompareCount(int32_t count) const
    {
        return ((count + 63) / 64) * 64;
    }

    __aicore__ inline void StoreTile(
        int64_t offset, int32_t count, const LocalTensor<T>& rawTarget,
        const LocalTensor<float>& work, event_t slot)
    {
        if constexpr (std::is_same<T, float>::value) {
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopyPad(output_[offset], work, ByteParams(count, sizeof(T)));
        } else {
            Cast(rawTarget, work, RoundMode::CAST_RINT, count);
            SetFlag<HardEvent::V_MTE3>(slot);
            WaitFlag<HardEvent::V_MTE3>(slot);
            DataCopyPad(output_[offset], rawTarget, ByteParams(count, sizeof(T)));
        }
    }

    __aicore__ inline void AccumulateTile(int32_t count)
    {
        Sub(temp_, work_, compensation_, count);
        Add(work_, accumulator_, temp_, count);
        Sub(x_, work_, accumulator_, count);
        Sub(compensation_, x_, temp_, count);
        // Preserve an infinite sum when the error term would become NaN.
        Abs(x_, compensation_, count);
        Compares(mask_, x_, kFloatMax, CMPMODE::LE, CompareCount(count));
        Duplicate(x_, 0.0f, count);
        Select(compensation_, mask_, compensation_, x_, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
        // Keep untouched lanes in the accumulator for the final partial tile.
        Adds(accumulator_, work_, 0.0f, count);
    }

    __aicore__ inline void ReduceRepeatBlock(
        const LocalTensor<float>& destination,
        const LocalTensor<float>& source,
        uint32_t count)
    {
        SetVectorMask<uint8_t, MaskMode::COUNTER>(0, count);
        ReduceRepeat<ReduceType::SUM, float, float, false>(
            destination, source, MASK_PLACEHOLDER, 1, 1, 1, 8);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline LocalTensor<float> ReduceValues(
        const LocalTensor<float>& values, uint32_t count)
    {
        if (count == 1) {
            return values;
        }

        LocalTensor<float> source = values;
        LocalTensor<float> destination = temp_;
        uint32_t active = count;
        SetMaskCount();
        while (active > 1) {
            ReduceRepeatBlock(destination, source, active);
            const LocalTensor<float> previousSource = source;
            source = destination;
            destination = previousSource;
            active = (active + 63) / 64;
        }
        ResetMask();
        SetMaskNorm();
        return source;
    }

    __aicore__ inline void AccumulateMagnitude(uint32_t count, bool hasPrevious)
    {
        // Collect the L1 norm before different tiles can cancel in the same lane.
        Abs(x_, work_, count);
        SetMaskCount();
        ReduceRepeatBlock(hasPrevious ? targetValue_ : magnitude_, x_, count);
        ResetMask();
        SetMaskNorm();
        if (hasPrevious) {
            Add(magnitude_, magnitude_, targetValue_, (count + 63) / 64);
        }
    }

    __aicore__ inline void RecoverCancellation()
    {
        // Reproduce the FP32 summation order of the AArch64 CPU reference
        // for ill-conditioned inputs: four groups of four lanes, four levels.
        constexpr int32_t lanes = 4;
        constexpr int32_t rowSize = 4 * lanes;
        constexpr int32_t levels = 4;
        const int64_t rows = tiling_->totalNum / rowSize;
        int32_t bits = 0;
        for (int64_t v = rows - 1; v > 0; v >>= 1) {
            ++bits;
        }
        const int32_t shift = bits / levels > 4 ? bits / levels : 4;
        const int64_t radixMask = (int64_t{1} << shift) - 1;
        Duplicate(accumulator_, 0.0f, levels * rowSize);
        int64_t completed = 0;
        int32_t lastCount = 0;
        for (int64_t offset = 0; offset < tiling_->totalNum; offset += tiling_->ubFactor) {
            lastCount = TileCount(tiling_->totalNum - offset);
            LoadTile(offset, lastCount, true);
            ComputeTile(lastCount, x_, targetValue_, work_);
            for (int32_t j = 0; j + rowSize <= lastCount; j += rowSize) {
                Add(accumulator_, accumulator_, work_[j], rowSize);
                ++completed;
                // Carry a completed group to the next level, like a radix counter.
                for (int32_t level = 0; level + 1 < levels; ++level) {
                    if (((completed >> (level * shift)) & radixMask) != 0) {
                        break;
                    }
                    const auto source = accumulator_[level * rowSize];
                    const auto destination = accumulator_[(level + 1) * rowSize];
                    Add(destination, destination, source, rowSize);
                    Duplicate(source, 0.0f, rowSize);
                }
            }
        }
        for (int32_t level = 1; level < levels; ++level) {
            Add(accumulator_, accumulator_, accumulator_[level * rowSize], rowSize);
        }
        // The last zero to three complete vectors belong to group zero.
        // The scalar tail is accumulated before the four lane sums.
        Fence<HardEvent::V_S>();
        const int32_t vectorEnd = lastCount / lanes * lanes;
        const int32_t rowEnd = lastCount / rowSize * rowSize;
        float sum = 0.0f;
        for (int32_t j = vectorEnd; j < lastCount; ++j) {
            sum += work_.GetValue(j);
        }
        for (int32_t i = 0; i < lanes; ++i) {
            float value = accumulator_.GetValue(i);
            for (int32_t j = rowEnd; j < vectorEnd; j += lanes) {
                value += work_.GetValue(j + i);
            }
            for (int32_t j = lanes; j < rowSize; j += lanes) {
                value += accumulator_.GetValue(j + i);
            }
            sum += value;
        }
        Fence<HardEvent::S_V>();
        Duplicate(work_, sum, 1);
        StoreReduction(work_);
    }

    __aicore__ inline void FinishReduction(const LocalTensor<float>& total)
    {
        Fence<HardEvent::V_S>();
        const float sum = total.GetValue(0);
        const float magnitude = targetValue_.GetValue(0);
        Fence<HardEvent::S_V>();
        // A small signed result relative to the L1 norm signals cancellation.
        const float absSum = sum < 0.0f ? -sum : sum;
        // Opposite partial overflows can also hide a finite reference result.
        if (!(absSum <= kFloatMax) || absSum < magnitude * (1.0f / 128.0f)) {
            RecoverCancellation();
        } else {
            StoreReduction(total);
        }
    }

    __aicore__ inline void StoreReduction(const LocalTensor<float>& total)
    {
        if (tiling_->reduction == POISSON_REDUCTION_MEAN && tiling_->totalNum > 1) {
            Duplicate(x_, static_cast<float>(tiling_->totalNum), 1);
            Div(work_, total, x_, 1);
            StoreTile(0, 1, rawTarget_, work_, EVENT_ID0);
        } else {
            StoreTile(0, 1, rawTarget_, total, EVENT_ID0);
        }
    }

    const PoissonNllLossTilingData* tiling_ = nullptr;
    GM_ADDR workspace_ = nullptr;

    GlobalTensor<T> inputX_;
    GlobalTensor<T> target_;
    GlobalTensor<T> output_;

    LocalTensor<T> rawX_;
    LocalTensor<T> rawTarget_;
    LocalTensor<float> x_;
    LocalTensor<float> targetValue_;
    LocalTensor<float> work_;
    LocalTensor<float> temp_;
    LocalTensor<float> accumulator_;
    LocalTensor<float> compensation_;
    LocalTensor<float> magnitude_;
    LocalTensor<uint8_t> mask_;
};

template <typename T>
class PoissonNllLossTiny {
public:
    __aicore__ inline void Run(
        GM_ADDR inputX, GM_ADDR target, GM_ADDR loss, const PoissonNllLossTilingData& tiling)
    {
        InitSocState();
        const uint32_t count = static_cast<uint32_t>(tiling.totalNum);
        GlobalTensor<T> inputGm;
        GlobalTensor<T> targetGm;
        GlobalTensor<T> outputGm;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(inputX));
        targetGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(target));
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ T*>(loss));

        LocalMemAllocator<Hardware::UB> allocator;
        const auto rawX = allocator.template Alloc<T, POISSON_FP32_REPEAT>();
        const auto rawTarget = allocator.template Alloc<T, POISSON_FP32_REPEAT>();
        const auto values = allocator.template Alloc<float, POISSON_FP32_REPEAT>();
        const auto scratch = allocator.template Alloc<float, POISSON_FP32_REPEAT>();
        const DataCopyExtParams inputCopy{1, count * static_cast<uint32_t>(sizeof(T)), 0, 0, 0};
        DataCopyPad(rawX, inputGm, inputCopy, DataCopyPadExtParams<T>{});
        DataCopyPad(rawTarget, targetGm, inputCopy, DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();

        const UnaryRepeatParams unary{};
        const BinaryRepeatParams binary{};
        SetVectorMask<float>(count);
        LocalTensor<float> x;
        LocalTensor<float> t;
        if constexpr (std::is_same_v<T, float>) {
            x = rawX.template ReinterpretCast<float>();
            t = rawTarget.template ReinterpretCast<float>();
        } else {
            x = allocator.template Alloc<float, POISSON_FP32_REPEAT>();
            t = allocator.template Alloc<float, POISSON_FP32_REPEAT>();
            Cast<float, T, false>(x, rawX, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unary);
            Cast<float, T, false>(t, rawTarget, RoundMode::CAST_NONE, MASK_PLACEHOLDER, 1, unary);
        }

        if (tiling.logInput != 0) {
            Exp<float, false>(values, x, MASK_PLACEHOLDER, 1, unary);
            Mul<float, false>(scratch, t, x, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(values, values, scratch, MASK_PLACEHOLDER, 1, binary);
        } else {
            Adds<float, false>(scratch, x, tiling.eps, MASK_PLACEHOLDER, 1, unary);
            Ln<float, false>(scratch, scratch, MASK_PLACEHOLDER, 1, unary);
            Mul<float, false>(values, t, scratch, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(values, x, values, MASK_PLACEHOLDER, 1, binary);
        }

        if (tiling.full != 0) {
            AddStirling(x, t, values, scratch, unary, binary);
        }

        // Host selects this entry for elementwise output and scalar inputs.
        if constexpr (std::is_same_v<T, float>) {
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(outputGm, values, inputCopy);
        } else {
            Cast<T, float, false>(rawTarget, values, RoundMode::CAST_RINT, MASK_PLACEHOLDER, 1, unary);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(outputGm, rawTarget, inputCopy);
        }
        ResetMask();
        PipeBarrier<PIPE_ALL>();
    }

private:
    __aicore__ inline void AddStirling(
        const LocalTensor<float>& x, const LocalTensor<float>& t, const LocalTensor<float>& values,
        const LocalTensor<float>& scratch, const UnaryRepeatParams& unary, const BinaryRepeatParams& binary)
    {
        Maxs<float, false>(scratch, t, kOne, MASK_PLACEHOLDER, 1, unary);
        Ln<float, false>(scratch, scratch, MASK_PLACEHOLDER, 1, unary);
        Mul<float, false>(x, scratch, t, MASK_PLACEHOLDER, 1, binary);
        Sub<float, false>(x, x, t, MASK_PLACEHOLDER, 1, binary);
        Muls<float, false>(scratch, t, kTwoPi, MASK_PLACEHOLDER, 1, unary);
        Ln<float, false>(scratch, scratch, MASK_PLACEHOLDER, 1, unary);
        Muls<float, false>(scratch, scratch, kHalf, MASK_PLACEHOLDER, 1, unary);
        Add<float, false>(x, x, scratch, MASK_PLACEHOLDER, 1, binary);

        // The single comparison result fits in CMPMASK; select consumes it directly.
        Duplicate<float, false>(scratch, kOne, MASK_PLACEHOLDER, 1, 1, 8);
        Compare<float, false>(t, scratch, CMPMODE::GT, MASK_PLACEHOLDER, binary);
        PipeBarrier<PIPE_V>();
        Duplicate<float, false>(scratch, 0.0f, MASK_PLACEHOLDER, 1, 1, 8);
        Select<float, SELMODE::VSEL_CMPMASK_SPR>(t, x, scratch, 1, binary);
        Add<float, false>(values, values, t, MASK_PLACEHOLDER, 1, binary);
    }
};

} // namespace NsPoissonNllLoss

#endif
