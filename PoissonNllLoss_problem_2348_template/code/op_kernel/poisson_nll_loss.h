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
constexpr float kLogTwoPi = 1.83787706640934548f;
constexpr float kMaxReuseEps = 0.125f;
template <typename T>
__aicore__ inline bool ReuseTargetLog(const PoissonNllLossTilingData& tiling)
{
    return std::is_same_v<T, half> && (tiling.logInput != 0 || tiling.eps <= kMaxReuseEps);
}

// Limit the error of uncompensated lane additions before the final tree.
constexpr int32_t kPlainTiles = POISSON_PLAIN_TILES;

template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

// Six FP32 vectors and two 32-byte-aligned tables fit in the 32 KiB reserve.
constexpr uint32_t kLogChunk = 1024;
constexpr uint32_t kLogTableStride = 24;
constexpr uint32_t kLogElements = 6 * kLogChunk + 2 * kLogTableStride;
constexpr float kFloatMax = 3.4028234663852886e38f;

__aicore__ inline void SetLogCenter(
    const LocalTensor<float>& table, uint32_t index, int32_t high, float low)
{
    table.SetValue(index, static_cast<float>(high) / 65536.0f);
    table.SetValue(kLogTableStride + index, low);
}

__aicore__ inline void InitLogTable(const LocalTensor<float>& buffer, const PoissonNllLossTilingData& tiling)
{
    if (tiling.full == 0 || ReuseTargetLog<half>(tiling)) {
        return;
    }
    // For c = 1 + i/16, store round(log(c)*2^16) and the remaining low part.
    const auto table = buffer[6 * kLogChunk];
    SetLogCenter(table, 0, 0, 0.000000000000e+00f);
    SetLogCenter(table, 1, 3973, 1.452871122340e-06f);
    SetLogCenter(table, 2, 7719, 4.428829459557e-07f);
    SetLogCenter(table, 3, 11262, 5.774504784228e-06f);
    SetLogCenter(table, 4, 14624, -9.799357902351e-07f);
    SetLogCenter(table, 5, 17821, 6.835600829258e-06f);
    SetLogCenter(table, 6, 20870, 2.803384159589e-06f);
    SetLogCenter(table, 7, 23783, 5.713415930975e-06f);
    SetLogCenter(table, 8, 26573, -6.693649648115e-06f);
    SetLogCenter(table, 9, 29248, -1.959871580470e-06f);
    SetLogCenter(table, 10, 31818, 3.665391075824e-06f);
    SetLogCenter(table, 11, 34292, -6.250766702132e-06f);
    SetLogCenter(table, 12, 36675, -3.009317648406e-07f);
    SetLogCenter(table, 13, 38975, -4.195964244724e-06f);
    SetLogCenter(table, 14, 41196, 7.585203624094e-06f);
    SetLogCenter(table, 15, 43345, 6.270331302516e-06f);
    SetLogCenter(table, 16, 45426, 1.428606820286e-06f);
    Fence<HardEvent::S_V>();
}

// Full losses with large eps can cancel to within one ULP of the products.
// Keep the low part of log(z) through the last addition.
__aicore__ inline void ReducedLog(const LocalTensor<float>& value, const LocalTensor<float>& power,
    const LocalTensor<float>& buffer, uint32_t count)
{
    const auto mantissa = buffer;
    const auto center = buffer[kLogChunk];
    const auto tmp = buffer[2 * kLogChunk];
    const auto high = buffer[3 * kLogChunk];
    const auto low = buffer[4 * kLogChunk];
    const auto ratio = buffer[5 * kLogChunk];
    const auto table = buffer[6 * kLogChunk];

    // z = m * 2^k, 1 <= m < 2. Round m to c on the 1/16 grid.
    const auto exponent = power.ReinterpretCast<int32_t>();
    const auto bits = value.ReinterpretCast<int32_t>();
    const auto mBits = mantissa.ReinterpretCast<int32_t>();
    ShiftRight(exponent, bits, 23, count);
    Adds(exponent, exponent, -127, count);
    ShiftLeft(mBits, exponent, 23, count);
    Sub(mBits, bits, mBits, count);
    Cast(power, exponent, RoundMode::CAST_NONE, count);
    constexpr float centerBias = 786432.0f;
    Adds(center, mantissa, centerBias, count);
    Adds(center, center, -centerBias, count);

    // A center step advances the FP32 bit pattern by 2^19 and the table
    // address by four bytes. Gather both parts using the same byte offset.
    const auto offsets = tmp.ReinterpretCast<int32_t>();
    Adds(offsets, center.ReinterpretCast<int32_t>(), -0x3f800000, count);
    ShiftRight(offsets, offsets, 17, count);
    const auto byteOffsets = tmp.ReinterpretCast<uint32_t>();
    Gather(high, table, byteOffsets, 0, count);
    Gather(low, table, byteOffsets, kLogTableStride * sizeof(float), count);
    Axpy(high, power, 0.693145751953125f, count);
    Axpy(low, power, 1.4286068202862268e-6f, count);

    // Preserve +inf and NaN when extracting the exponent from the bits.
    Mins(tmp, value, kFloatMax, count);
    Sub(value, value, tmp, count);
    Add(high, high, value, count);

    // Split r = (m-c)/c into q (a multiple of 2^-13) and a residual
    // from the exact product q*c. The high sum stays on the 2^-16 grid.
    Sub(mantissa, mantissa, center, count);
    Div(ratio, mantissa, center, count);
    constexpr float ratioBias = 1536.0f;
    Adds(tmp, ratio, ratioBias, count);
    Adds(tmp, tmp, -ratioBias, count);
    Add(high, high, tmp, count);
    Mul(tmp, tmp, center, count);
    Sub(mantissa, mantissa, tmp, count);
    Div(mantissa, mantissa, center, count);
    Add(low, low, mantissa, count);

    // log1p(r) - r, with |r| <= 1/32. Truncation error is below 1.2e-13.
    Muls(value, ratio, -1.0f / 8.0f, count);
    for (int32_t degree = 7; degree >= 3; --degree) {
        const float sign = (degree & 1) != 0 ? 1.0f : -1.0f;
        Adds(value, value, sign / degree, count);
        Mul(value, value, ratio, count);
    }
    Adds(value, value, -0.5f, count);
    Mul(tmp, ratio, ratio, count);
    Mul(value, value, tmp, count);
    Add(value, value, low, count);
    Add(value, value, high, count);
}

template <typename T, bool tiny = false>
__aicore__ inline void LogValue(const LocalTensor<float>& value, const LocalTensor<float>& scratch,
    const PoissonNllLossTilingData& tiling, const UnaryRepeatParams& unary,
    const LocalTensor<float>& buffer, uint32_t count)
{
    if (tiling.full == 0 || !std::is_same_v<T, half> || ReuseTargetLog<T>(tiling)) {
        Ln<float, false>(value, value, MASK_PLACEHOLDER, 1, unary);
        return;
    }
    ResetMask();
    SetMaskNorm();
    for (uint32_t pos = 0; pos < count; pos += kLogChunk) {
        const uint32_t remaining = count - pos;
        ReducedLog(value[pos], scratch[pos], buffer, remaining < kLogChunk ? remaining : kLogChunk);
    }
    if constexpr (tiny) {
        SetVectorMask<float>(count);
    } else {
        SetMaskCount();
        SetVectorMask<uint8_t, MaskMode::COUNTER>(0, count);
    }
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

template <typename T, bool kReduction, bool kParallelReduction = false, bool kDoubleBuffer = false, bool kGrouped = false>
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
        // A2 Select uses temporary UB starting at 184 KiB. Each comparison
        // emits one bit per element. Round the mask up to a 512-byte bank cycle.
        constexpr bool packMask = kReduction && std::is_same_v<T, half>;
        const uint32_t maskBytes = packMask ? (n + 4095) / 4096 * 512 : n;
        mask_ = allocator.template Alloc<uint8_t>(maskBytes);

        if constexpr (std::is_same<T, float>::value) {
            x_ = rawX_.template ReinterpretCast<float>();
            targetValue_ = rawTarget_.template ReinterpretCast<float>();
        } else {
            logBuffer_ = allocator.template Alloc<float, kLogElements>();
            InitLogTable(logBuffer_, *tiling_);
            x_ = allocator.template Alloc<float>(n);
            targetValue_ = allocator.template Alloc<float>(n);
        }
        if constexpr (kReduction) {
            accumulator_ = allocator.template Alloc<float>(n);
            compensation_ = allocator.template Alloc<float>(n);
            const uint32_t normCount = (n + 511) / 512 * 8;
            constexpr uint32_t slotCount = 2 * POISSON_PARTIAL_SLOT_BYTES / sizeof(float);
            magnitude_ = allocator.template Alloc<float>(normCount < slotCount ? slotCount : normCount);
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
        const bool useCompensation = end - begin > kPlainTiles * tiling_->ubFactor;
        int32_t groupCount = 0;
        int32_t lastCount = 0;
        for (int64_t offset = begin; offset < end; offset += tiling_->ubFactor) {
            const int32_t count = TileCount(end - offset);
            const bool hasPrevious = offset > begin;
            if constexpr (kParallelReduction && std::is_same_v<T, half>) {
                if (end - begin > 2 * tiling_->ubFactor) {
                    CastAndPrefetch(offset, begin, end, count);
                } else {
                    LoadTile(offset, count, hasPrevious);
                }
            } else {
                LoadTile(offset, count, hasPrevious);
            }
            ComputeTile(count, x_, targetValue_, work_);
            if constexpr (kGrouped) {
                AccumulateMagnitude(count, hasPrevious);
                AccumulateGroup(count, groupCount, !hasPrevious, offset + count == end);
            } else if (multipleTiles) {
                if (useCompensation) {
                    AccumulateMagnitude(count, hasPrevious);
                } else if (hasPrevious) {
                    Abs(x_, work_, count);
                    Add(compensation_, compensation_, x_, count);
                } else {
                    // Reuse the idle compensation buffer for the L1 norm.
                    Abs(compensation_, work_, count);
                }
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
        const uint32_t active = multipleTiles ? tiling_->ubFactor : lastCount;
        LocalTensor<float> sum = multipleTiles ? accumulator_ : work_;
        LocalTensor<float> magnitude = multipleTiles ? compensation_ : x_;
        if (kGrouped || useCompensation) {
            if constexpr (!kGrouped) {
                Sub(accumulator_, accumulator_, compensation_, active);
            }
            const auto scale = ReduceValues(magnitude_, (active + 63) / 64);
            Adds(targetValue_, scale, 0.0f, 1);
            magnitude = targetValue_;
            sum = ReduceValues(accumulator_, active);
        } else {
            if (!multipleTiles) {
                Abs(magnitude, sum, active);
            }
            ReducePair(sum, magnitude, active);
        }
        if constexpr (kParallelReduction) {
            // Reuse the magnitude scratch space for two aligned workspace slots.
            const uint32_t plane = ExchangePartialSums(workspace_, sum, magnitude, magnitude_, work_);
            if (plane != 0) {
                sum = work_;
                magnitude = work_[plane];
                ReducePair(sum, magnitude, plane);
                FinishReduction(sum, magnitude);
            }
        } else {
            FinishReduction(sum, magnitude);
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

    __aicore__ inline void CastAndPrefetch(int64_t offset, int64_t begin, int64_t end, int32_t count)
    {
        if (offset == begin) {
            CopyInputs(offset, count, rawX_, rawTarget_);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
        Cast(x_, rawX_, RoundMode::CAST_NONE, count);
        Cast(targetValue_, rawTarget_, RoundMode::CAST_NONE, count);

        // Both FP16 inputs are dead after the casts. The loss and both
        // accumulators use only FP32 tensors while MTE2 replaces the inputs.
        const int64_t next = offset + tiling_->ubFactor;
        if (next < end) {
            Fence<HardEvent::V_MTE2>();
            CopyInputs(next, TileCount(end - next), rawX_, rawTarget_);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
        }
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

    template <bool exact = false>
    __aicore__ inline void ComputeTile(
        int32_t count, const LocalTensor<float>& x, const LocalTensor<float>& targetValue,
        const LocalTensor<float>& work)
    {
        const UnaryRepeatParams unary{};
        const BinaryRepeatParams binary{};
        SetMaskCount();
        SetVectorMask<uint8_t, MaskMode::COUNTER>(0, count);
        if (tiling_->logInput != 0) {
            Exp<float, false>(work, x, MASK_PLACEHOLDER, 1, unary);
            Mul<float, false>(temp_, targetValue, x, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(work, work, temp_, MASK_PLACEHOLDER, 1, binary);
        } else {
            Adds<float, false>(temp_, x, tiling_->eps, MASK_PLACEHOLDER, 1, unary);
            LogValue<T>(temp_, work, *tiling_, unary, logBuffer_, count);
            Mul<float, false>(work, targetValue, temp_, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(work, x, work, MASK_PLACEHOLDER, 1, binary);
        }

        if (tiling_->full != 0) {
            Maxs<float, false>(temp_, targetValue, kOne, MASK_PLACEHOLDER, 1, unary);
            LogValue<T>(temp_, x, *tiling_, unary, logBuffer_, count);
            Mul<float, false>(x, temp_, targetValue, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(x, x, targetValue, MASK_PLACEHOLDER, 1, binary);
            if (!exact && ReuseTargetLog<T>(*tiling_)) {
                Adds<float, false>(temp_, temp_, kLogTwoPi, MASK_PLACEHOLDER, 1, unary);
            } else {
                Muls<float, false>(temp_, targetValue, kTwoPi, MASK_PLACEHOLDER, 1, unary);
                Ln<float, false>(temp_, temp_, MASK_PLACEHOLDER, 1, unary);
            }
            Muls<float, false>(temp_, temp_, kHalf, MASK_PLACEHOLDER, 1, unary);
            Add<float, false>(x, x, temp_, MASK_PLACEHOLDER, 1, binary);
        }
        ResetMask();
        SetMaskNorm();
        if (tiling_->full != 0) {
            Compares(mask_, targetValue, kOne, CMPMODE::GT, CompareCount(count));
            Duplicate(temp_, 0.0f, count);
            Select(targetValue, mask_, x, temp_, SELMODE::VSEL_TENSOR_TENSOR_MODE, count);
            Add(work, work, targetValue, count);
        }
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

    // At most eight groups of eight tiles. In this range the compensation
    // buffer holds the current group, and accumulator_ holds completed groups.
    __aicore__ inline void AccumulateGroup(int32_t count, int32_t& groupCount, bool first, bool last)
    {
        const int32_t tile = tiling_->ubFactor;
        if (first) {
            Duplicate(accumulator_, 0.0f, tile);
        }
        if (groupCount == 0) {
            // A final group may start with a partial tile.
            Duplicate(compensation_, 0.0f, tile);
        }
        Add(compensation_, compensation_, work_, count);
        ++groupCount;
        if (groupCount == POISSON_GROUP_TILES || last) {
            Add(accumulator_, accumulator_, compensation_, tile);
            groupCount = 0;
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

    // Independent source/destination pairs share a mask and one barrier per level.
    __aicore__ inline void ReducePair(
        LocalTensor<float>& sum, LocalTensor<float>& magnitude, uint32_t count)
    {
        LocalTensor<float> nextSum = temp_;
        LocalTensor<float> nextMagnitude = targetValue_;
        SetMaskCount();
        while (count > 1) {
            SetVectorMask<uint8_t, MaskMode::COUNTER>(0, count);
            ReduceRepeat<ReduceType::SUM, float, float, false>(
                nextSum, sum, MASK_PLACEHOLDER, 1, 1, 1, 8);
            ReduceRepeat<ReduceType::SUM, float, float, false>(
                nextMagnitude, magnitude, MASK_PLACEHOLDER, 1, 1, 1, 8);
            PipeBarrier<PIPE_V>();
            const auto oldSum = sum;
            const auto oldMagnitude = magnitude;
            sum = nextSum;
            magnitude = nextMagnitude;
            nextSum = oldSum;
            nextMagnitude = oldMagnitude;
            count = (count + 63) / 64;
        }
        ResetMask();
        SetMaskNorm();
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
            ComputeTile<true>(lastCount, x_, targetValue_, work_);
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

    __aicore__ inline void FinishReduction(const LocalTensor<float>& total, const LocalTensor<float>& norm)
    {
        Fence<HardEvent::V_S>();
        const float sum = total.GetValue(0);
        const float magnitude = norm.GetValue(0);
        Fence<HardEvent::S_V>();
        // A small signed result relative to the L1 norm signals cancellation.
        const float absSum = sum < 0.0f ? -sum : sum;
        // Opposite partial overflows can also hide a finite reference result.
        const bool reused = tiling_->full != 0 && ReuseTargetLog<T>(*tiling_);
        const float threshold = reused ? 0.125f : (1.0f / 128.0f);
        const float outputScale = tiling_->reduction == POISSON_REDUCTION_MEAN
            ? static_cast<float>(tiling_->totalNum) : 1.0f;
        const bool nearHalfOverflow = std::is_same_v<T, half> && absSum >= 65456.0f * outputScale &&
            absSum <= 65584.0f * outputScale;
        if (!(absSum <= kFloatMax) || absSum < magnitude * threshold || nearHalfOverflow) {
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
    LocalTensor<float> logBuffer_;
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
        LocalTensor<float> logBuffer;
        if constexpr (std::is_same_v<T, float>) {
            x = rawX.template ReinterpretCast<float>();
            t = rawTarget.template ReinterpretCast<float>();
        } else {
            logBuffer = allocator.template Alloc<float, kLogElements>();
            InitLogTable(logBuffer, tiling);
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
            LogValue<T, true>(scratch, values, tiling, unary, logBuffer, count);
            Mul<float, false>(values, t, scratch, MASK_PLACEHOLDER, 1, binary);
            Sub<float, false>(values, x, values, MASK_PLACEHOLDER, 1, binary);
        }

        if (tiling.full != 0) {
            AddStirling(x, t, values, scratch, unary, binary, tiling, logBuffer);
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
        const LocalTensor<float>& scratch, const UnaryRepeatParams& unary, const BinaryRepeatParams& binary,
        const PoissonNllLossTilingData& tiling, const LocalTensor<float>& logBuffer)
    {
        Maxs<float, false>(scratch, t, kOne, MASK_PLACEHOLDER, 1, unary);
        LogValue<T, true>(scratch, x, tiling, unary, logBuffer, tiling.totalNum);
        Mul<float, false>(x, scratch, t, MASK_PLACEHOLDER, 1, binary);
        Sub<float, false>(x, x, t, MASK_PLACEHOLDER, 1, binary);
        if (ReuseTargetLog<T>(tiling)) {
            Adds<float, false>(scratch, scratch, kLogTwoPi, MASK_PLACEHOLDER, 1, unary);
        } else {
            Muls<float, false>(scratch, t, kTwoPi, MASK_PLACEHOLDER, 1, unary);
            Ln<float, false>(scratch, scratch, MASK_PLACEHOLDER, 1, unary);
        }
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
