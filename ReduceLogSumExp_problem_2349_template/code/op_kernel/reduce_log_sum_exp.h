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
            if (outerCount == 1 && innerSize <= t->ubFactor) {
                constexpr int align = 32 / sizeof(T);
                const int n = static_cast<int>(innerSize);
                const int pitch = (n + align - 1) / align * align;
                // Vector repeat counts are uint8_t on A2.
                const int capacity = static_cast<int>(t->ubFactor / pitch);
                const int rowsPerBatch = capacity < 255 ? capacity : 255;
                for (int64_t out = begin; out < end; out += rowsPerBatch) {
                    const int rows = static_cast<int>(end - out < rowsPerBatch ? end - out : rowsPerBatch);
                    if (rows == 1) ReduceSingleTileRow(out);
                    else ReduceRowBatch(out, rows, n, pitch);
                }
            } else {
                for (int64_t out = begin; out < end; ++out) ReduceRow(out);
            }
        } else {
            ConfigureColumnRuns();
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
        for (int32_t i = t->rank - 1; i >= 0; --i) {
            const int64_t dim = t->inputDims[i];
            const bool reduced = (mask & (1U << i)) != 0;
            outputDims[i] = reduced ? 1 : dim;
            reduceDims[i] = reduced ? dim : 1;
            outputs *= outputDims[i];
            reduceCount *= reduceDims[i];
            // Unit axes change the logical shape but never interrupt a contiguous run.
            if (dim == 1) {
                groupDims[i] = 1;
                continue;
            }
            if (innerSize == 1) lastAxisReduced = reduced;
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

    __aicore__ inline void ConvertInput(int n)
    {
        const auto raw = rawIn.Get<T>();
        if constexpr (std::is_same<T, float>::value) {
            Muls(v, raw.template ReinterpretCast<float>(), 1.0f, n);
        } else {
            Cast(v, raw, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
    }

    __aicore__ inline void Load(int64_t off, int n)
    {
        auto raw = rawIn.Get<T>();
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
        ConvertInput(n);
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

    // The single-tile maximum leaves the original input available in UB.
    __aicore__ inline void ReduceSingleTileRow(int64_t out)
    {
        const int n = static_cast<int>(innerSize);
        Load(out * innerSize, n);
        ReduceMax(m, v, b, n);
        const float rowMax = ReadScalar(m);
        if ((__builtin_bit_cast(uint32_t, rowMax) & 0x7fffffffU) >= 0x7f800000U) {
            StoreRowValue(out, rowMax);
            return;
        }
        Adds(v, v, -rowMax, n);
        PipeBarrier<PIPE_V>();
        Exp(v, v, n);
        PipeBarrier<PIPE_V>();
        ReduceSum(s, v, b, n);
        PipeBarrier<PIPE_V>();
        Ln(v, s, 1);
        PipeBarrier<PIPE_V>();
        Adds(v, v, rowMax, 1);
        PipeBarrier<PIPE_V>();
        Store(out, 1);
    }

    // Pad each transferred row to one UB block boundary for vector access.
    __aicore__ inline void ReduceRowBatch(int64_t out, int rows, int n, int pitch)
    {
        auto raw = rawIn.Get<T>();
        const DataCopyExtParams copy{
            static_cast<uint16_t>(rows), static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[out * innerSize], copy, DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
        ConvertInput(rows * pitch);

        // A short row uses one or a few masked repeats. Compute one segment
        // per row in parallel, then combine the partials as dense vectors.
        constexpr int valuesPerRepeat = 256 / sizeof(float);
        const int segments = (n + valuesPerRepeat - 1) / valuesPerRepeat;
        if (segments <= 8 && segments <= rows) {
            ReduceRowRepeats(rows, n, pitch);
        } else {
            ReduceRowScalars(rows, n, pitch);
        }
        FinishBatch(out, rows);
    }

    __aicore__ inline void ReduceRowRepeats(int rows, int n, int pitch)
    {
        constexpr int width = 256 / sizeof(float);
        const uint8_t step = static_cast<uint8_t>(pitch / (32 / sizeof(float)));
        const uint8_t repeats = static_cast<uint8_t>(rows);
        const BinaryRepeatParams subtract{1, 1, 0, step, step, 1};
        const UnaryRepeatParams exponential{1, 1, step, step};
        for (int off = 0; off < n; off += width) {
            const int valid = n - off < width ? n - off : width;
            WholeReduceMax(off == 0 ? m : b, v[off], valid, rows, 1, 1, step, ReduceOrder::ORDER_ONLY_VALUE);
            PipeBarrier<PIPE_V>();
            if (off != 0) {
                Max(m, m, b, rows);
                PipeBarrier<PIPE_V>();
            }
        }

        // Brcb expands one row maximum to one 32-byte block. Reuse that
        // block across the row by setting the second source block stride to 0.
        Brcb(a, m, static_cast<uint8_t>((rows + 7) / 8), {1, 8});
        PipeBarrier<PIPE_V>();
        for (int off = 0; off < n; off += width) {
            const int valid = n - off < width ? n - off : width;
            Sub(v[off], v[off], a, valid, repeats, subtract);
            PipeBarrier<PIPE_V>();
            Exp(v[off], v[off], valid, repeats, exponential);
            PipeBarrier<PIPE_V>();
            WholeReduceSum(off == 0 ? s : b, v[off], valid, rows, 1, 1, step);
            PipeBarrier<PIPE_V>();
            if (off != 0) {
                Add(s, s, b, rows);
                PipeBarrier<PIPE_V>();
            }
        }
    }

    __aicore__ inline void ReduceRowScalars(int rows, int n, int pitch)
    {
        for (int i = 0; i < rows; ++i) {
            auto row = v[i * pitch];
            ReduceMax(a, row, b, n);
            const float rowMax = ReadScalar(a);
            m.SetValue(i, rowMax);
            if ((__builtin_bit_cast(uint32_t, rowMax) & 0x7fffffffU) < 0x7f800000U) {
                Adds(row, row, -rowMax, n);
                PipeBarrier<PIPE_V>();
                Exp(row, row, n);
                PipeBarrier<PIPE_V>();
                ReduceSum(a, row, b, n);
                s.SetValue(i, ReadScalar(a));
            } else {
                s.SetValue(i, 1.0f);
            }
        }

        Fence<HardEvent::S_V>();
    }

    __aicore__ inline void FinishBatch(int64_t out, int rows)
    {
        Ln(v, s, rows);
        PipeBarrier<PIPE_V>();
        Add(v, v, m, rows);
        PipeBarrier<PIPE_V>();
        Abs(a, m, rows);
        PipeBarrier<PIPE_V>();
        Compares(finite, a, kInf, CMPMODE::LT, CompareCount(rows));
        PipeBarrier<PIPE_V>();
        Select(v, finite, v, m, SELMODE::VSEL_TENSOR_TENSOR_MODE, rows);
        PipeBarrier<PIPE_V>();
        Store(out, rows);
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

    // Find the longest initial run of reduction indices with a uniform GM stride.
    __aicore__ inline void ConfigureColumnRuns()
    {
        for (int32_t axis = t->rank - 1; axis >= 0; --axis) {
            if (reduceDims[axis] <= 1) continue;
            if (columnRows == 1) columnStride = t->inputStrides[axis];
            if (t->inputStrides[axis] != columnRows * columnStride) break;
            columnRows *= reduceDims[axis];
        }
    }

    __aicore__ inline void LoadColumnBatch(int64_t off, int n, int pitch, int rows)
    {
        auto raw = rawIn.Get<T>();
        auto copy = Params(n);
        if (rows > 1) {
            if (columnStride == n && pitch == n) {
                copy = Params(rows * n);
            } else {
                copy.blockCount = static_cast<uint16_t>(rows);
                copy.srcStride = static_cast<uint32_t>((columnStride - n) * sizeof(T));
            }
        }
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[off], copy, DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
    }

    // Repeat the same maximum vector across rows. For wide rows it costs
    // fewer instructions to subtract one whole row at a time.
    __aicore__ inline void ShiftColumns(int rows, int pitch, int n)
    {
        constexpr int width = 256 / sizeof(float);
        constexpr int block = 32 / sizeof(float);
        if (pitch / block > 255 || (n + width - 1) / width > rows) {
            for (int i = 0; i < rows; ++i) {
                Sub(v[i * pitch], v[i * pitch], m, n);
            }
        } else {
            const uint8_t step = static_cast<uint8_t>(pitch / block);
            const BinaryRepeatParams subtract{1, 1, 1, step, step, 0};
            for (int first = 0; first < rows; first += 255) {
                const int count = rows - first < 255 ? rows - first : 255;
                for (int col = 0; col < n; col += width) {
                    const int valid = n - col < width ? n - col : width;
                    auto dst = v[first * pitch + col];
                    Sub(dst, dst, m[col], valid, static_cast<uint8_t>(count), subtract);
                }
            }
        }
        PipeBarrier<PIPE_V>();
        Exp(v, v, rows * pitch);
        PipeBarrier<PIPE_V>();
    }

    // Each level pairs whole rows. With an odd height, the middle row
    // remains in the live prefix. Padding lanes never mix with valid columns.
    template <bool FindMax>
    __aicore__ inline void FoldColumns(int rows, int pitch)
    {
        while (rows > 1) {
            const int pairs = rows / 2;
            rows -= pairs;
            if constexpr (FindMax) {
                Max(v, v, v[rows * pitch], pairs * pitch);
            } else {
                Add(v, v, v[rows * pitch], pairs * pitch);
            }
            PipeBarrier<PIPE_V>();
        }
    }

    template <bool FindMax>
    __aicore__ inline void ColumnPass(int64_t base, int n, int pitch, int64_t rowsPerCopy, bool reuseRaw)
    {
        for (int64_t run = 0; run < reduceCount; run += columnRows) {
            const int64_t runBase = base + Offset(run, reduceDims);
            for (int64_t first = 0; first < columnRows; first += rowsPerCopy) {
                const int64_t left = columnRows - first;
                const int rows = static_cast<int>(left < rowsPerCopy ? left : rowsPerCopy);
                if (FindMax || !reuseRaw) LoadColumnBatch(runBase + first * columnStride, n, pitch, rows);
                ConvertInput(rows * pitch);
                if constexpr (!FindMax) ShiftColumns(rows, pitch, n);
                FoldColumns<FindMax>(rows, pitch);

                if constexpr (FindMax) {
                    if (run == 0 && first == 0) {
                        Muls(m, v, 1.0f, n);
                    } else {
                        Max(m, m, v, n);
                    }
                } else if (reuseRaw) {
                    Muls(s, v, 1.0f, n);
                } else {
                    // Compensate across batches and disjoint groups.
                    Add(v, v, b, n);
                    PipeBarrier<PIPE_V>();
                    Add(a, s, v, n);
                    PipeBarrier<PIPE_V>();
                    Sub(b, a, s, n);
                    PipeBarrier<PIPE_V>();
                    Sub(b, v, b, n);
                    Muls(s, a, 1.0f, n);
                }
                PipeBarrier<PIPE_V>();
            }
        }
    }

    // Consecutive lanes are independent outputs with a common reduction schedule.
    __aicore__ inline void ReduceColumns(int64_t base, int64_t out, int n)
    {
        // Each GM burst takes n elements and occupies a whole number of 32-byte UB blocks.
        constexpr int align = 32 / sizeof(T);
        constexpr int64_t maxSourceGap = 0xffffffffULL / sizeof(T);
        constexpr int64_t maxBurstCount = 4095;
        const int pitch = (n + align - 1) / align * align;
        const int64_t capacity = t->ubFactor / pitch;
        const int64_t rowsPerCopy = columnStride - n > maxSourceGap ? 1 :
            (capacity < maxBurstCount ? capacity : maxBurstCount);
        const bool reuseRaw = columnRows == reduceCount && reduceCount <= rowsPerCopy;
        ColumnPass<true>(base, n, pitch, rowsPerCopy, false);
        if (!reuseRaw) {
            Duplicate(s, 0.0f, n);
            Duplicate(b, 0.0f, n);
            PipeBarrier<PIPE_V>();
        }
        ColumnPass<false>(base, n, pitch, rowsPerCopy, reuseRaw);
        if (!reuseRaw) {
            Add(s, s, b, n);
            PipeBarrier<PIPE_V>();
        }
        FinishBatch(out, n);
    }

    int64_t outputDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t reduceDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t groupDims[REDUCE_LOG_SUM_EXP_MAX_RANK];
    int64_t outputCount = 0;
    int64_t reduceCount = 1;
    int64_t innerSize = 1;
    int64_t outerCount = 1;
    int64_t columnRows = 1;
    int64_t columnStride = 0;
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
