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
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR y, const ReduceLogSumExpTilingData* data)
    {
        t = data;
        input.SetGlobalBuffer((__gm__ T*)x);
        output.SetGlobalBuffer((__gm__ T*)y);
        const uint32_t n = t->ubFactor;
        pipe.InitBuffer(rawIn, n * sizeof(T));
        pipe.InitBuffer(rawOut, n * sizeof(T));
        pipe.InitBuffer(fp, 5 * n * sizeof(float));
        // The output staging buffer is idle until Store. Four 32-byte aligned
        // packed masks fit even for 16-bit output (ubFactor >= 256).
        const uint32_t maskStride = ((n + 255) / 256) * 32;
        valid = rawOut.Get<uint8_t>();
        finite = valid[maskStride];
        notPosInf = valid[2 * maskStride];
        notNegInf = valid[3 * maskStride];
        v = fp.Get<float>();
        m = v[n];
        s = v[2*n];
        a = v[3*n];
        b = v[4*n];
    }

    __aicore__ inline void Process()
    {
        int64_t begin = 0;
        int64_t end = t->outputCount;
        const uint32_t blocks = GetBlockNum();
        if (blocks > 1) {
            const uint32_t id = GetBlockIdx();
            constexpr int64_t align = 32 / sizeof(T);
            const int64_t units = t->outputCount / align;
            const int64_t perCore = units / blocks;
            const int64_t extra = units % blocks;
            begin = (id * perCore + (id < extra ? id : extra)) * align;
            if (id + 1 < blocks) end = begin + (perCore + (id < extra)) * align;
        }
        if (t->reduceCount == 1) {
            for (int64_t off = begin; off < end; off += t->ubFactor) {
                const int n = Tile(end - off);
                auto raw = rawIn.Get<T>();
                DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
                Fence<HardEvent::MTE2_MTE3>();
                DataCopyPad(output[off], raw, Params(n));
                Fence<HardEvent::MTE3_MTE2>();
            }
        } else if (t->lastAxisReduced) {
            for (int64_t out = begin; out < end; ++out) ReduceRow(out);
        } else {
            int64_t group = begin / t->innerSize;
            int64_t col = begin % t->innerSize;
            while (begin < end) {
                const int64_t base = Offset(group, t->groupDims);
                const int64_t groupLeft = t->innerSize - col;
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
    static constexpr float kNaN = __builtin_nanf("");

    __aicore__ inline int CompareCount(int n)
    {
        // 910B count-mode compares require complete 256-byte repeats.
        // Only the first n mask bits are consumed by Select.
        return ((n + 63) / 64) * 64;
    }

    __aicore__ inline void SelectOr(const LocalTensor<float>& dst, const LocalTensor<uint8_t>& mask,
                                    const LocalTensor<float>& src, float fallback, int n)
    {
        Select(dst, mask, src, fallback, SELMODE::VSEL_TENSOR_SCALAR_MODE, n);
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void StoreRowValue(int64_t out, float value)
    {
        Duplicate(v, value, 1);
        PipeBarrier<PIPE_V>();
        Store(out, 1);
    }

    __aicore__ inline void ReduceRow(int64_t out)
    {
        const int64_t base = Offset(out, t->outputDims);
        float maxSeen = 0.0f;
        for (int64_t group = 0; group < t->outerCount; ++group) {
            const int64_t row = base + Offset(group, t->groupDims);
            for (int64_t col = 0; col < t->innerSize; col += t->ubFactor) {
                const int n = Tile(t->innerSize - col);
                Load(row + col, n);
                Compare(valid, v, v, CMPMODE::EQ, CompareCount(n));
                PipeBarrier<PIPE_V>();
                SelectOr(a, valid, v, kInf, n);
                ReduceMax(m, a, b, n);
                const float tileMax = ReadScalar(m);
                if (tileMax == kInf) {
                    Duplicate(s, 0.0f, n);
                    PipeBarrier<PIPE_V>();
                    SelectOr(s, valid, s, 1.0f, n);
                    ReduceMax(m, s, b, n);
                    if (ReadScalar(m) != 0.0f) {
                        StoreRowValue(out, kNaN);
                        return;
                    }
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
        for (int64_t group = 0; group < t->outerCount; ++group) {
            const int64_t row = base + Offset(group, t->groupDims);
            for (int64_t col = 0; col < t->innerSize; col += t->ubFactor) {
                const int n = Tile(t->innerSize - col);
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
        const int rounded = CompareCount(n);
        const int maskWords = rounded / 16;
        Load(base, n);
        Compare(valid, v, v, CMPMODE::EQ, rounded);
        Muls(m, v, 1.0f, n);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 1; row < t->reduceCount; ++row) {
            Load(base + Offset(row, t->reduceDims), n);
            Compare(finite, v, v, CMPMODE::EQ, rounded);
            Max(m, m, v, n);
            PipeBarrier<PIPE_V>();
            auto all = valid.ReinterpretCast<uint16_t>();
            And(all, all, finite.ReinterpretCast<uint16_t>(), maskWords);
            PipeBarrier<PIPE_V>();
        }

        Abs(a, m, n);
        Compares(notPosInf, m, kInf, CMPMODE::NE, rounded);
        Compares(notNegInf, m, -kInf, CMPMODE::NE, rounded);
        PipeBarrier<PIPE_V>();
        Compares(finite, a, kInf, CMPMODE::LT, rounded);
        PipeBarrier<PIPE_V>();
        auto active = finite.ReinterpretCast<uint16_t>();
        And(active, active, valid.ReinterpretCast<uint16_t>(), maskWords);
        PipeBarrier<PIPE_V>();
        // Inactive lanes use zero for both operands throughout the exponential
        // pass. Their finite dummy sums are replaced after compensation.
        SelectOr(m, finite, m, 0.0f, n);

        Duplicate(s, 0.0f, n);
        Duplicate(b, 0.0f, n);
        PipeBarrier<PIPE_V>();
        for (int64_t row = 0; row < t->reduceCount; ++row) {
            Load(base + Offset(row, t->reduceDims), n);
            SelectOr(v, finite, v, 0.0f, n);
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
        SelectOr(v, notPosInf, v, kInf, n);
        SelectOr(v, notNegInf, v, -kInf, n);
        SelectOr(v, valid, v, kNaN, n);
        Store(out, n);
    }

    const ReduceLogSumExpTilingData* t;
    TPipe pipe;
    TBuf<TPosition::VECCALC> rawIn, rawOut, fp;
    GlobalTensor<T> input, output;
    LocalTensor<float> v, m, s, a, b;
    LocalTensor<uint8_t> valid, finite, notPosInf, notNegInf;
};
} // namespace NsReduceLogSumExp
#endif
