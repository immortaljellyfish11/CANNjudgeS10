#ifndef REDUCELOGSUMEXP_H
#define REDUCELOGSUMEXP_H

#include "kernel_operator.h"
#include "reduce_log_sum_exp_tiling_data.h"
#include "reduce_log_sum_exp_tiling_key.h"

namespace NsReduceLogSumExp {
using namespace AscendC;

template <HardEvent event>
__aicore__ inline void Fence()
{
    SetFlag<event>(EVENT_ID0);
    WaitFlag<event>(EVENT_ID0);
}

template <typename T>
class ReduceLogSumExp {
public:
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y, const ReduceLogSumExpTilingData* data)
    {
        t = data;
        input.SetGlobalBuffer((__gm__ T*)x);
        output.SetGlobalBuffer((__gm__ T*)y);
        if (!ConfigureReduction(axes)) return;
        const uint32_t n = t->ubFactor;
        pipe.InitBuffer(rawIn, n * sizeof(T));
        pipe.InitBuffer(rawOut, n * sizeof(T));
        pipe.InitBuffer(fp, 5 * n * sizeof(float));
        finite = rawOut.Get<uint8_t>();
        v = fp.Get<float>();
        m = v[n];
        s = v[2*n];
        a = v[3*n];
        b = v[4*n];
    }

    __aicore__ inline void Process()
    {
        if (outputCount == 0) return;
        int64_t begin = 0;
        int64_t end = outputCount;
        const uint32_t blocks = GetBlockNum();
        if (blocks > 1) {
            const uint32_t id = GetBlockIdx();
            constexpr int64_t align = 32 / sizeof(T);
            const int64_t units = outputCount / align;
            const int64_t perCore = units / blocks;
            const int64_t extra = units % blocks;
            begin = (id * perCore + (id < extra ? id : extra)) * align;
            if (id + 1 < blocks) end = begin + (perCore + (id < extra)) * align;
        }
        if (begin >= end) return;
        if (reduceCount == 0) {
            for (int64_t off = begin; off < end; off += t->ubFactor) {
                const int n = Tile(end - off);
                Duplicate(v, -kInf, n);
                PipeBarrier<PIPE_V>();
                Store(off, n);
            }
        } else if (reduceCount == 1) {
            for (int64_t off = begin; off < end; off += t->ubFactor) {
                const int n = Tile(end - off);
                auto raw = rawIn.Get<T>();
                DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
                Fence<HardEvent::MTE2_MTE3>();
                DataCopyPad(output[off], raw, Params(n));
                Fence<HardEvent::MTE3_MTE2>();
            }
        } else if (lastAxisReduced) {
            for (int64_t out = begin; out < end; ++out) ReduceRow(out);
        } else {
            int64_t group = begin / innerSize;
            int64_t col = begin % innerSize;
            while (begin < end) {
                const int64_t base = Offset(group, groupDims);
                const int64_t groupLeft = innerSize - col;
                const int64_t span = groupLeft < end - begin ? groupLeft : end - begin;
                for (int64_t j = 0; j < span; j += t->ubFactor) {
                    ReduceColumns(base + col + j, begin + j, Tile(span - j));
                }
                begin += span;
                ++group;
                col = 0;
            }
        }
    }

private:
    __aicore__ inline bool ConfigureReduction(GM_ADDR axes)
    {
        GlobalTensor<int32_t> axesGm;
        axesGm.SetGlobalBuffer((__gm__ int32_t*)axes);
        uint32_t mask = 0;
        for (int32_t i = 0; i < t->axesSize; ++i) {
            int32_t axis = axesGm.GetValue(i);
            if (axis < -t->rank || axis >= t->rank) return false;
            if (axis < 0) axis += t->rank;
            const uint32_t bit = 1U << axis;
            if ((mask & bit) != 0) return false;
            mask |= bit;
        }
        int64_t outputs = 1;
        bool trailing = true;
        lastAxisReduced = t->rank > 0 && (mask & (1U << (t->rank - 1))) != 0;
        for (int32_t i = t->rank - 1; i >= 0; --i) {
            const int64_t dim = t->inputDims[i];
            const bool reduced = (mask & (1U << i)) != 0;
            outputDims[i] = reduced ? 1 : dim;
            reduceDims[i] = reduced ? dim : 1;
            outputs *= outputDims[i];
            reduceCount *= reduceDims[i];
            trailing = trailing && (reduced == lastAxisReduced);
            if (trailing) innerSize *= dim;
            groupDims[i] = !trailing && (reduced == lastAxisReduced) ? dim : 1;
            outerCount *= groupDims[i];
        }
        if (outputs != t->outputCapacity) return false;
        outputCount = outputs;
        return outputCount > 0;
    }

    __aicore__ inline DataCopyExtParams Params(int n)
    {
        return {1, static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
    }
    __aicore__ inline int Tile(int64_t left)
    {
        return static_cast<int>(left < t->ubFactor ? left : t->ubFactor);
    }
    __aicore__ inline int64_t Offset(int64_t index, const int64_t* dims)
    {
        int64_t off = 0;
        for (int i = t->rank - 1; i >= 0 && index; --i) {
            off += (index % dims[i]) * t->inputStrides[i];
            index /= dims[i];
        }
        return off;
    }

    __aicore__ inline void Load(int64_t off, int n)
    {
        auto raw = rawIn.Get<T>();
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
        if constexpr (std::is_same<T, float>::value) {
            Muls(v, raw.template ReinterpretCast<float>(), 1.0f, n);
        } else {
            Cast(v, raw, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
    }
    __aicore__ inline void Store(int64_t off, int n)
    {
        auto raw = rawOut.Get<T>();
        if constexpr (std::is_same<T, float>::value) {
            Muls(raw.template ReinterpretCast<float>(), v, 1.0f, n);
        } else {
            Cast(raw, v, RoundMode::CAST_RINT, n);
        }
        Fence<HardEvent::V_MTE3>();
        DataCopyPad(output[off], raw, Params(n));
        Fence<HardEvent::MTE3_V>();
    }
    __aicore__ inline float ReadScalar(const LocalTensor<float>& vec)
    {
        Fence<HardEvent::V_S>();
        float value = vec.GetValue(0);
        Fence<HardEvent::S_V>();
        return value;
    }

    static constexpr float kInf = __builtin_inff();

    __aicore__ inline int CompareCount(int n)
    {
        // 910B count-mode compares require complete 256-byte repeats.
        // Only the first n mask bits are consumed by Select.
        return ((n + 63) / 64) * 64;
    }

    __aicore__ inline void StoreRowValue(int64_t out, float value)
    {
        Duplicate(v, value, 1);
        PipeBarrier<PIPE_V>();
        Store(out, 1);
    }

    __aicore__ inline void ReduceRow(int64_t out)
    {
        const int64_t base = Offset(out, outputDims);
        float maxSeen = 0.0f;
        for (int64_t group = 0; group < outerCount; ++group) {
            const int64_t row = base + Offset(group, groupDims);
            for (int64_t col = 0; col < innerSize; col += t->ubFactor) {
                const int n = Tile(innerSize - col);
                Load(row + col, n);
                // FP32 ReduceMax on 910B propagates any NaN in the tile.
                ReduceMax(m, v, b, n);
                const float tileMax = ReadScalar(m);
                if ((__builtin_bit_cast(uint32_t, tileMax) & 0x7fffffffU) > 0x7f800000U) {
                    StoreRowValue(out, tileMax);
                    return;
                }
                if ((group == 0 && col == 0) || tileMax > maxSeen) maxSeen = tileMax;
            }
        }

        if (maxSeen == kInf || maxSeen == -kInf) {
            StoreRowValue(out, maxSeen);
            return;
        }

        float sum = 0.0f;
        float residual = 0.0f;
        for (int64_t group = 0; group < outerCount; ++group) {
            const int64_t row = base + Offset(group, groupDims);
            for (int64_t col = 0; col < innerSize; col += t->ubFactor) {
                const int n = Tile(innerSize - col);
                Load(row + col, n);
                Adds(v, v, -maxSeen, n);
                PipeBarrier<PIPE_V>();
                Exp(v, v, n);
                PipeBarrier<PIPE_V>();
                ReduceSum(s, v, b, n);
                // Positive residual stores the mass lost in the preceding rounded addition.
                const volatile float term = ReadScalar(s) + residual;
                const volatile float next = sum + term;
                const volatile float increment = next - sum;
                residual = term - increment;
                sum = next;
            }
        }
        Duplicate(v, sum + residual, 1);
        PipeBarrier<PIPE_V>();
        Ln(v, v, 1);
        PipeBarrier<PIPE_V>();
        Adds(v, v, maxSeen, 1);
        PipeBarrier<PIPE_V>();
        Store(out, 1);
    }

    // Consecutive lanes are independent outputs with a common reduction schedule.
    __aicore__ inline void ReduceColumns(int64_t base, int64_t out, int n)
    {
        Load(base, n);
        Muls(m, v, 1.0f, n);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 1; row < reduceCount; ++row) {
            Load(base + Offset(row, reduceDims), n);
            Max(m, m, v, n);
            PipeBarrier<PIPE_V>();
        }

        Duplicate(s, 0.0f, n);
        Duplicate(b, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 0; row < reduceCount; ++row) {
            Load(base + Offset(row, reduceDims), n);
            Sub(v, v, m, n);
            PipeBarrier<PIPE_V>();
            Exp(v, v, n);
            PipeBarrier<PIPE_V>();
            Add(v, v, b, n);  // Correct this exponential by the previous residual.
            PipeBarrier<PIPE_V>();
            Add(a, s, v, n);
            PipeBarrier<PIPE_V>();
            Sub(b, a, s, n);
            PipeBarrier<PIPE_V>();
            Sub(b, v, b, n);
            Muls(s, a, 1.0f, n);
            PipeBarrier<PIPE_V>();
        }
        Add(s, s, b, n);
        PipeBarrier<PIPE_V>();
        Ln(v, s, n);
        PipeBarrier<PIPE_V>();
        Add(v, v, m, n);
        PipeBarrier<PIPE_V>();
        // Each lane is independent. Its FP32 maximum already has the
        // required exceptional value (NaN, +inf, or an all--inf maximum).
        Abs(a, m, n);
        PipeBarrier<PIPE_V>();
        Compares(finite, a, kInf, CMPMODE::LT, CompareCount(n));
        PipeBarrier<PIPE_V>();
        Select(v, finite, v, m, SELMODE::VSEL_TENSOR_TENSOR_MODE, n);
        PipeBarrier<PIPE_V>();
        Store(out, n);
    }

    int64_t outputDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t reduceDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t groupDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t outputCount = 0;
    int64_t reduceCount = 1;
    int64_t innerSize = 1;
    int64_t outerCount = 1;
    bool lastAxisReduced = false;
    const ReduceLogSumExpTilingData* t;
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawIn, rawOut, fp;
    GlobalTensor<T> input, output;
    LocalTensor<float> v, m, s, a, b;
    LocalTensor<uint8_t> finite;
};
} // namespace NsReduceLogSumExp
#endif
