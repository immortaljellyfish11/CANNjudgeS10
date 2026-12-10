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
    template <bool kParallel>
    __aicore__ inline void Init(GM_ADDR x, GM_ADDR axes, GM_ADDR y, const ReduceLogSumExpTilingData* data)
    {
        InitSocState();
        t = data;
        input.SetGlobalBuffer((__gm__ T*)x);
        output.SetGlobalBuffer((__gm__ T*)y);
        if constexpr (!kParallel) {
            if (!ConfigureReduction(axes)) return;
        }
        const uint32_t n = t->ubFactor;
        LocalMemAllocator<Hardware::UB> allocator;
        // A single contiguous row can borrow the output slot and the maximum
        // scratch slot until it is reduced. The other paths use n elements.
        rawIn = allocator.template Alloc<T>(2 * n);
        rawOut = rawIn[n];
        finite = rawOut.template ReinterpretCast<uint8_t>();
        v = allocator.template Alloc<float>(5 * n);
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
                auto raw = rawIn;
                DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
                Fence<HardEvent::MTE2_MTE3>();
                DataCopyPad(output[off], raw, Params(n));
                Fence<HardEvent::MTE3_MTE2>();
            }
        } else if (lastAxisReduced) {
            if (outerCount == 1 && innerSize <= 2 * t->ubFactor) {
                constexpr int align = 32 / sizeof(T);
                const int n = static_cast<int>(innerSize);
                const int pitch = (n + align - 1) / align * align;
                // Vector repeat counts are uint8_t on A2.
                const int capacity = pitch > t->ubFactor ? 1 : static_cast<int>(t->ubFactor / pitch);
                const int rowsPerBatch = capacity < 255 ? capacity : 255;
                for (int64_t out = begin; out < end; out += rowsPerBatch) {
                    const int rows = static_cast<int>(end - out < rowsPerBatch ? end - out : rowsPerBatch);
                    if (rows == 1) ReduceSingleTileRow(out);
                    else ReduceRowBatch(out, rows, n, pitch);
                }
            } else if (outerCount == 1) {
                for (int64_t out = begin; out < end; ++out) ReduceLongRow(out);
            } else if (reduceCount <= t->ubFactor) {
                ReduceGroupedRows(begin, end);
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

    __aicore__ inline void ProcessColumnSlices(GM_ADDR axes, GM_ADDR workspace)
    {
        constexpr int align = 32 / sizeof(T);
        constexpr int stateAlign = 32 / sizeof(float);
        const int cores = GetBlockNum();
        const int id = GetBlockIdx();
        const int n = static_cast<int>(t->outputCapacity);
        const int pitch = (n + align - 1) / align * align;
        const int stride = (n + stateAlign - 1) / stateAlign * stateAlign;
        const int plane = cores * stride;
        const int64_t perCore = t->inputDims[0] / cores;
        const int extra = static_cast<int>(t->inputDims[0] % cores);
        const int64_t first = id * perCore + (id < extra ? id : extra);
        const int64_t rows = perCore + (id < extra);
        // Keep one FP32 state per column for the entire core. Balance the
        // minimum number of batches rather than leaving a tiny final DMA.
        const int fit = static_cast<int>(2 * t->ubFactor / pitch);
        const int capacity = fit < REDUCE_LOG_SUM_EXP_MAX_DMA_ROWS ? fit : REDUCE_LOG_SUM_EXP_MAX_DMA_ROWS;
        const int64_t batches = 1 + (rows - 1) / capacity;
        const int batchRows = static_cast<int>(1 + (rows - 1) / batches);
        columnStride = n;
        Duplicate(a, -kInf, stride);
        Duplicate(s, 0.0f, stride);
        PipeBarrier<PIPE_V>();
        if (batches > REDUCE_LOG_SUM_EXP_MAX_STREAM_BATCHES) {
            FixedColumnState(first * n, rows, n, pitch, stride, batchRows);
        } else {
            StreamColumns<true>(first * n, 0, n, pitch, batchRows, rows);
        }

        GlobalTensor<float> partials;
        partials.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));
        Fence<HardEvent::V_MTE3>();
        DataCopy(partials[id * stride], a, stride);
        DataCopy(partials[plane + id * stride], s, stride);
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0, PIPE_S>(8);
        if (id != 0 || !ConfigureReduction(axes)) return;
        Fence<HardEvent::S_MTE2>();
        DataCopy(a, partials, plane);
        DataCopy(b, partials[plane], plane);
        Fence<HardEvent::MTE2_V>();

        // Rescale each partial sum to the global per-column maximum.
        Muls(v, a, 1.0f, plane);
        PipeBarrier<PIPE_V>();
        FoldColumns<true>(cores, stride);
        Muls(m, v, 1.0f, n);
        PipeBarrier<PIPE_V>();
        Muls(v, a, 1.0f, plane);
        PipeBarrier<PIPE_V>();
        ShiftColumns(cores, stride, n, m);
        Mul(v, v, b, plane);
        PipeBarrier<PIPE_V>();
        FoldColumns<false>(cores, stride);
        Muls(s, v, 1.0f, n);
        PipeBarrier<PIPE_V>();
        FinishBatch(0, n);
    }

    __aicore__ inline void ProcessRows(GM_ADDR axes, GM_ADDR workspace)
    {
        constexpr uint32_t slot = REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES / sizeof(float);
        const int id = GetBlockIdx();
        const int cores = GetBlockNum();
        const int rows = static_cast<int>(t->outputCapacity);
        const int perCore = rows / cores;
        const int extra = rows % cores;
        const int first = id * perCore + (id < extra ? id : extra);
        const int count = perCore + (id < extra);
        const int64_t width = t->inputDims[t->rank - 1];
        // The row reducer uses only the prefix of b. Keep complete 32-byte
        // slots after it until all local rows can be sent in a single DMA.
        LocalTensor<float> local = b[REDUCE_LOG_SUM_EXP_ROW_SCRATCH];
        Duplicate(local, 0.0f, count * slot);
        PipeBarrier<PIPE_V>();
        for (int i = 0; i < count; ++i) {
            float maximum;
            float sum;
            ReduceRange((first + i) * width, width, maximum, sum);
            auto result = local[i * slot];
            if (AbsBits(maximum) >= 0x7f800000U) {
                Duplicate(result, maximum, 1);
            } else {
                Duplicate(result, sum, 1);
                PipeBarrier<PIPE_V>();
                Ln(result, result, 1);
                PipeBarrier<PIPE_V>();
                Adds(result, result, maximum, 1);
            }
        }

        GlobalTensor<float> results;
        results.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));
        Fence<HardEvent::V_MTE3>();
        DataCopy(results[first * slot], local, count * slot);
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<0, PIPE_MTE3>(8);
        CrossCoreWaitFlag<0, PIPE_S>(8);
        if (id != 0 || !ConfigureReduction(axes)) return;
        Fence<HardEvent::S_MTE2>();
        DataCopy(m, results, rows * slot);
        Fence<HardEvent::MTE2_V>();
        // Each slot has one value and seven zeros. Emit one value per repeat.
        // The repeat count is eight bits. Keep the next destination
        // 32-byte aligned by packing a multiple of eight outputs at a time.
        constexpr int group = 248;
        for (int start = 0; start < rows; start += group) {
            const int number = rows - start < group ? rows - start : group;
            WholeReduceSum(v[start], m[start * slot], slot, static_cast<uint8_t>(number), 1, 1, 1);
        }
        PipeBarrier<PIPE_V>();
        Store(0, rows);
    }

    __aicore__ inline void ProcessParallel(GM_ADDR axes, GM_ADDR workspace)
    {
        constexpr int64_t align = 512 / sizeof(T);
        constexpr uint32_t slotElements = REDUCE_LOG_SUM_EXP_PARTIAL_SLOT_BYTES / sizeof(float);
        constexpr uint16_t syncFlag = 8;
        const uint32_t blocks = GetBlockNum();
        const uint32_t block = GetBlockIdx();
        const int64_t units = t->inputCount / align;
        const int64_t perCore = units / blocks;
        const int64_t extra = units % blocks;
        const int64_t begin = (block * perCore + (block < extra ? block : extra)) * align;
        const int64_t end = block + 1 == blocks ? t->inputCount : begin + (perCore + (block < extra)) * align;

        float localMax;
        float localSum;
        ReduceRange(begin, end - begin, localMax, localSum);

        // The identities in the padding lanes let core 0 reduce both dense planes.
        const uint32_t plane = blocks * slotElements;
        GlobalTensor<float> partials;
        partials.SetGlobalBuffer((__gm__ float*)GetUserWorkspace(workspace));
        Duplicate(a, -kInf, slotElements);
        Duplicate(b, 0.0f, slotElements);
        PipeBarrier<PIPE_V>();
        Duplicate(a, localMax, 1);
        Duplicate(b, localSum, 1);
        Fence<HardEvent::V_MTE3>();
        DataCopy(partials[block * slotElements], a, slotElements);
        DataCopy(partials[plane + block * slotElements], b, slotElements);
        PipeBarrier<PIPE_MTE3>();
        CrossCoreSetFlag<0, PIPE_MTE3>(syncFlag);
        CrossCoreWaitFlag<0, PIPE_S>(syncFlag);
        // All cores reach the barrier, even when the supplied axes tensor is invalid.
        if (block != 0 || !ConfigureReduction(axes)) return;

        Fence<HardEvent::S_MTE2>();
        DataCopy(m, partials, plane);
        DataCopy(s, partials[plane], plane);
        Fence<HardEvent::MTE2_V>();
        TileReduce<true>(a, m, plane);
        const float maxSeen = ReadScalar(a);
        if (AbsBits(maxSeen) >= 0x7f800000U) {
            StoreRowValue(0, maxSeen);
            return;
        }
        Adds(m, m, -maxSeen, plane);
        PipeBarrier<PIPE_V>();
        Exp(m, m, plane);
        PipeBarrier<PIPE_V>();
        Mul(m, m, s, plane);
        PipeBarrier<PIPE_V>();
        TileReduce<false>(a, m, plane);
        PipeBarrier<PIPE_V>();
        Ln(v, a, 1);
        PipeBarrier<PIPE_V>();
        Adds(v, v, maxSeen, 1);
        PipeBarrier<PIPE_V>();
        Store(0, 1);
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

    __aicore__ inline void ConvertInput(const LocalTensor<T>& raw, int n)
    {
        if constexpr (std::is_same<T, float>::value) {
            Muls(v, raw.template ReinterpretCast<float>(), 1.0f, n);
        } else {
            Cast(v, raw, RoundMode::CAST_NONE, n);
        }
        PipeBarrier<PIPE_V>();
    }

    // Rows consume the original input once. FP32 can arrive directly in v.
    // Columns retain rawIn for a second pass over the same values.
    __aicore__ inline LocalTensor<T> RowInput()
    {
        if constexpr (std::is_same<T, float>::value) return v;
        return rawIn;
    }

    __aicore__ inline void ConvertRows(int n)
    {
        if constexpr (!std::is_same<T, float>::value) ConvertInput(rawIn, n);
    }

    __aicore__ inline void Load(int64_t off, int n)
    {
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(RowInput(), input[off], Params(n), DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
        ConvertRows(n);
    }

    __aicore__ inline void Store(int64_t off, int n)
    {
        if constexpr (std::is_same<T, float>::value) {
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(output[off], v, Params(n));
        } else {
            Cast(rawOut, v, RoundMode::CAST_RINT, n);
            Fence<HardEvent::V_MTE3>();
            DataCopyPad(output[off], rawOut, Params(n));
        }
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

    // Use an explicit vector tree so static UB needs no TPipe event allocator.
    // Each vector repeat produces one dense partial. The largest tile needs
    // at most 512 partials and eight second-level results.
    template <bool FindMax>
    __aicore__ inline void TileReduce(const LocalTensor<float>& dst,
        const LocalTensor<float>& src, int n)
    {
        auto values = src;
        SetMaskCount();
        int level = 0;
        do {
            const int next = (n + 63) / 64;
            const auto partials = next == 1 ? dst : b[level * 512];
            SetVectorMask<float, MaskMode::COUNTER>(0, n);
            if constexpr (FindMax) {
                WholeReduceMax<float, false>(partials, values, MASK_PLACEHOLDER,
                    1, 1, 1, 8, ReduceOrder::ORDER_ONLY_VALUE);
            } else {
                WholeReduceSum<float, false>(partials, values, MASK_PLACEHOLDER, 1, 1, 1, 8);
            }
            PipeBarrier<PIPE_V>();
            values = partials;
            ++level;
            n = next;
        } while (n > 1);
        ResetMask();
        SetMaskNorm();
    }

    // The single-tile maximum leaves the original input available in UB.
    __aicore__ inline void ReduceSingleTileRow(int64_t out)
    {
        const int n = static_cast<int>(innerSize);
        Load(out * innerSize, n);
        TileReduce<true>(a, v, n);
        const float rowMax = ReadScalar(a);
        if ((__builtin_bit_cast(uint32_t, rowMax) & 0x7fffffffU) >= 0x7f800000U) {
            StoreRowValue(out, rowMax);
            return;
        }
        Adds(v, v, -rowMax, n);
        PipeBarrier<PIPE_V>();
        Exp(v, v, n);
        PipeBarrier<PIPE_V>();
        TileReduce<false>(s, v, n);
        PipeBarrier<PIPE_V>();
        Ln(v, s, 1);
        PipeBarrier<PIPE_V>();
        Adds(v, v, rowMax, 1);
        PipeBarrier<PIPE_V>();
        Store(out, 1);
    }

    // Pack a set of disjoint reduction spans into each UB row. Fill the
    // rounded tail of every span with the neutral value for logsumexp.
    __aicore__ inline T NegativeInfinity()
    {
        if constexpr (std::is_same<T, float>::value) {
            return -kInf;
        } else {
            constexpr uint16_t bits = std::is_same<T, half>::value ? 0xfc00U : 0xff80U;
            return __builtin_bit_cast(T, bits);
        }
    }

    __aicore__ inline void ReduceGroupedRows(int64_t begin, int64_t end)
    {
        constexpr int align = 32 / sizeof(T);
        const int width = static_cast<int>(innerSize);
        const int pitch = (width + align - 1) / align * align;
        const int packed = static_cast<int>(outerCount) * pitch;
        if (packed > t->ubFactor) {
            for (int64_t out = begin; out < end; ++out) ReduceRow(out);
            return;
        }
        int64_t run = 1;
        for (int i = t->rank - 1; i >= 0; --i) {
            if (outputDims[i] <= 1) continue;
            if (t->inputStrides[i] != run * innerSize) break;
            run *= outputDims[i];
        }
        const int64_t stride = Offset(1, groupDims);
        const bool regular = stride - width <= static_cast<int64_t>(0xffffffffU / sizeof(T)) &&
            Offset(outerCount - 1, groupDims) == stride * (outerCount - 1);
        const int capacity = static_cast<int>(t->ubFactor / packed);
        const int batch = capacity < 255 ? capacity : 255;
        const DataCopyPadExtParams<T> pad{true, 0, static_cast<uint8_t>(pitch - width), NegativeInfinity()};
        while (begin < end) {
            const int64_t groupLeft = run - begin % run;
            const int64_t remaining = end - begin < groupLeft ? end - begin : groupLeft;
            const int rows = static_cast<int>(remaining < batch ? remaining : batch);
            const int64_t base = Offset(begin, outputDims);
            auto copy = Params(width);
            Fence<HardEvent::V_MTE2>();
            if (regular && rows < outerCount) {
                copy.blockCount = static_cast<uint16_t>(outerCount);
                copy.srcStride = static_cast<uint32_t>((stride - width) * sizeof(T));
                for (int row = 0; row < rows; ++row) {
                    DataCopyPad(RowInput()[row * packed], input[base + row * innerSize], copy, pad);
                }
            } else {
                copy.blockCount = static_cast<uint16_t>(rows);
                copy.dstStride = static_cast<uint32_t>((packed - pitch) / align);
                for (int64_t group = 0; group < outerCount; ++group) {
                    const int64_t offset = regular ? stride * group : Offset(group, groupDims);
                    DataCopyPad(RowInput()[group * pitch], input[base + offset], copy, pad);
                }
            }
            Fence<HardEvent::MTE2_V>();
            ComputeRowBatch(begin, rows, packed, packed);
            begin += rows;
        }
    }

    // Pad each transferred row to one UB block boundary for vector access.
    __aicore__ inline void ReduceRowBatch(int64_t out, int rows, int n, int pitch)
    {
        auto raw = RowInput();
        const DataCopyExtParams copy{
            static_cast<uint16_t>(rows), static_cast<uint32_t>(n * sizeof(T)), 0, 0, 0};
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[out * innerSize], copy, DataCopyPadExtParams<T>{});
        Fence<HardEvent::MTE2_V>();
        ComputeRowBatch(out, rows, n, pitch);
    }

    __aicore__ inline void ComputeRowBatch(int64_t out, int rows, int n, int pitch)
    {
        ConvertRows(rows * pitch);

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
            TileReduce<true>(a, row, n);
            const float rowMax = ReadScalar(a);
            m.SetValue(i, rowMax);
            if ((__builtin_bit_cast(uint32_t, rowMax) & 0x7fffffffU) < 0x7f800000U) {
                Adds(row, row, -rowMax, n);
                PipeBarrier<PIPE_V>();
                Exp(row, row, n);
                PipeBarrier<PIPE_V>();
                TileReduce<false>(a, row, n);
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

    __aicore__ inline uint32_t AbsBits(float value)
    {
        return __builtin_bit_cast(uint32_t, value) & 0x7fffffffU;
    }

    __aicore__ inline void PrefetchLongRowTile(const LocalTensor<T>& raw, int64_t off, int n)
    {
        // Wait for vector reads of this slot from earlier tiles before reuse.
        Fence<HardEvent::V_MTE2>();
        DataCopyPad(raw, input[off], Params(n), DataCopyPadExtParams<T>{});
        SetFlag<HardEvent::MTE2_V>(EVENT_ID1);
    }

    // The state of a tile is (maximum, sum of exponentials relative to that
    // maximum). Merge several states together so rescaling is a vector operation.
    __aicore__ inline void MergeTiles(LocalTensor<float> maxima, LocalTensor<float> sums,
        int count, float& maximum, float& sum)
    {
        Fence<HardEvent::S_V>();
        TileReduce<true>(s, maxima, count);
        maximum = ReadScalar(s);
        sum = 0.0f;
        if (AbsBits(maximum) >= 0x7f800000U) return;
        Adds(maxima, maxima, -maximum, count);
        PipeBarrier<PIPE_V>();
        Exp(maxima, maxima, count);
        PipeBarrier<PIPE_V>();
        Mul(maxima, maxima, sums, count);
        PipeBarrier<PIPE_V>();
        TileReduce<false>(s, maxima, count);
        sum = ReadScalar(s);
    }

    __aicore__ inline void ScanTiles(int64_t base, int64_t length, float& maximum, float& sum)
    {
        // v and m form a two-tile FP32 conversion area. a is the second
        // DMA slot. s contains a scratch block followed by two state arrays.
        constexpr int alignment = 512 / sizeof(T);
        const int tile = static_cast<int>(t->ubFactor * (sizeof(float) / sizeof(T))) / alignment * alignment;
        const int capacity = (static_cast<int>(t->ubFactor) - 8) / 16 * 8;
        const LocalTensor<T> slots[] = {rawIn, a.template ReinterpretCast<T>()};
        const auto maxima = s[8];
        const auto sums = s[8 + capacity];
        int active = 0;
        int slot = 0;
        int n = tile;
        PrefetchLongRowTile(slots[slot], base, n);
        for (int64_t col = 0; col < length;) {
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID1);
            const int64_t next = col + n;
            const int nextCount = static_cast<int>(length - next < tile ? length - next : tile);
            if (nextCount > 0) PrefetchLongRowTile(slots[slot ^ 1], base + next, nextCount);
            LocalTensor<float> values;
            if constexpr (std::is_same<T, float>::value) {
                values = slots[slot].template ReinterpretCast<float>();
            } else {
                ConvertInput(slots[slot], n);
                values = v;
            }
            TileReduce<true>(s, values, n);
            const float tileMax = ReadScalar(s);
            float tileSum = 0.0f;
            if (AbsBits(tileMax) < 0x7f800000U) {
                Adds(v, values, -tileMax, n);
                PipeBarrier<PIPE_V>();
                Exp(v, v, n);
                PipeBarrier<PIPE_V>();
                TileReduce<false>(s, v, n);
                tileSum = ReadScalar(s);
            }
            maxima.SetValue(active, tileMax);
            sums.SetValue(active, tileSum);
            ++active;
            if (active == capacity && nextCount > 0) {
                MergeTiles(maxima, sums, active, maximum, sum);
                maxima.SetValue(0, maximum);
                sums.SetValue(0, sum);
                active = 1;
            }
            slot ^= 1;
            col = next;
            n = nextCount;
        }
        MergeTiles(maxima, sums, active, maximum, sum);
    }

    __aicore__ inline void ReduceRange(int64_t base, int64_t length, float& maximum, float& sum)
    {
        if (length > 2 * t->ubFactor) {
            ScanTiles(base, length, maximum, sum);
            return;
        }
        const int n = static_cast<int>(length);
        Load(base, n);
        TileReduce<true>(a, v, n);
        maximum = ReadScalar(a);
        sum = 0.0f;
        if (AbsBits(maximum) >= 0x7f800000U) return;
        Adds(v, v, -maximum, n);
        PipeBarrier<PIPE_V>();
        Exp(v, v, n);
        PipeBarrier<PIPE_V>();
        TileReduce<false>(s, v, n);
        sum = ReadScalar(s);
    }

    __aicore__ inline void ReduceLongRow(int64_t out)
    {
        float maximum;
        float sum;
        ScanTiles(out * innerSize, innerSize, maximum, sum);
        if (AbsBits(maximum) >= 0x7f800000U) {
            StoreRowValue(out, maximum);
            return;
        }
        Duplicate(v, sum, 1);
        PipeBarrier<PIPE_V>();
        Ln(v, v, 1);
        PipeBarrier<PIPE_V>();
        Adds(v, v, maximum, 1);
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
                // A NaN in any tile takes precedence over a positive infinity.
                TileReduce<true>(m, v, n);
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
                TileReduce<false>(s, v, n);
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

    __aicore__ inline void CopyColumns(LocalTensor<T> raw, int64_t off, int n, int pitch, int rows)
    {
        auto copy = Params(n);
        if (rows > 1) {
            if (columnStride == n && pitch == n) {
                copy = Params(rows * n);
            } else {
                copy.blockCount = static_cast<uint16_t>(rows);
                copy.srcStride = static_cast<uint32_t>((columnStride - n) * sizeof(T));
            }
        }
        DataCopyPad(raw, input[off], copy, DataCopyPadExtParams<T>{});
    }

    // Repeat the same maximum vector across rows. For wide rows it costs
    // fewer instructions to subtract one whole row at a time.
    __aicore__ inline void ShiftColumns(int rows, int pitch, int n, const LocalTensor<float>& shift)
    {
        constexpr int width = 256 / sizeof(float);
        constexpr int block = 32 / sizeof(float);
        if (pitch / block > 255 || (n + width - 1) / width > rows) {
            for (int i = 0; i < rows; ++i) {
                Sub(v[i * pitch], v[i * pitch], shift, n);
            }
        } else {
            const uint8_t step = static_cast<uint8_t>(pitch / block);
            const BinaryRepeatParams subtract{1, 1, 1, step, step, 0};
            for (int first = 0; first < rows; first += 255) {
                const int count = rows - first < 255 ? rows - first : 255;
                for (int col = 0; col < n; col += width) {
                    const int valid = n - col < width ? n - col : width;
                    auto dst = v[first * pitch + col];
                    Sub(dst, dst, shift[col], valid, static_cast<uint8_t>(count), subtract);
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
                if (FindMax || !reuseRaw) {
                    Fence<HardEvent::V_MTE2>();
                    CopyColumns(rawIn, runBase + first * columnStride, n, pitch, rows);
                    Fence<HardEvent::MTE2_V>();
                }
                ConvertInput(rawIn, rows * pitch);
                if constexpr (!FindMax) ShiftColumns(rows, pitch, n, m);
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

    // Very long streams use one maximum for the entire core. The first
    // pass fixes that scale so rounding in repeated rescalings cannot build up.
    __aicore__ inline void FixedColumnState(int64_t base, int64_t rows, int n,
        int pitch, int stride, int batchRows)
    {
        auto shift = s[stride];
        for (int pass = 0; pass < 2; ++pass) {
            if (pass == 1) {
                // Preserve the original a for output. A core containing
                // only negative infinities must contribute exactly zero.
                Maxs(shift, a, -__FLT_MAX__, n);
                Duplicate(b, 0.0f, stride);
                PipeBarrier<PIPE_V>();
            }
            for (int64_t first = 0; first < rows;) {
                const int count = static_cast<int>(rows - first < batchRows ? rows - first : batchRows);
                Fence<HardEvent::V_MTE2>();
                CopyColumns(rawIn, base + first * columnStride, n, pitch, count);
                Fence<HardEvent::MTE2_V>();
                ConvertInput(rawIn, count * pitch);
                if (pass == 0) {
                    FoldColumns<true>(count, pitch);
                    Max(a, a, v, n);
                } else {
                    ShiftColumns(count, pitch, n, shift);
                    FoldColumns<false>(count, pitch);
                    // The fold has released m, the upper half of v.
                    Add(v, v, b, n);
                    PipeBarrier<PIPE_V>();
                    Add(m, s, v, n);
                    PipeBarrier<PIPE_V>();
                    Sub(b, m, s, n);
                    PipeBarrier<PIPE_V>();
                    Sub(b, v, b, n);
                    Muls(s, m, 1.0f, n);
                }
                PipeBarrier<PIPE_V>();
                first += count;
            }
        }
        Add(s, s, b, n);
        PipeBarrier<PIPE_V>();
    }

    // A batch either contains whole runs, or stops at the end of one run.
    // Limit rescalings per output and use compensated summation for longer chains.
    __aicore__ inline bool CanStreamColumns(int capacity)
    {
        constexpr int64_t maxBatches = REDUCE_LOG_SUM_EXP_MAX_STREAM_BATCHES;
        if (reduceCount > maxBatches * capacity) return false;
        if (columnRows == reduceCount) return true;
        const int64_t runs = reduceCount / columnRows;
        if (columnRows >= capacity) {
            const int64_t batchesPerRun = 1 + (columnRows - 1) / capacity;
            return runs * batchesPerRun <= maxBatches;
        }
        return runs <= maxBatches * (capacity / columnRows);
    }

    // rawIn and v each hold two tiles. Keep the running maximum in a
    // because the column fold may overwrite the adjacent scratch area m.
    template <bool Partial = false>
    __aicore__ inline void StreamColumns(int64_t base, int64_t out, int n, int pitch, int capacity,
        int64_t localRows = 0)
    {
        const int64_t total = Partial ? localRows : reduceCount;
        const int64_t runLength = Partial ? localRows : columnRows;
        const int batch = runLength < capacity ?
            static_cast<int>(capacity / runLength * runLength) : capacity;
        for (int64_t first = 0; first < total;) {
            int64_t left = total - first;
            if (runLength >= capacity && runLength < total) {
                left = runLength - first % runLength;
            }
            const int rows = static_cast<int>(left < batch ? left : batch);
            Fence<HardEvent::V_MTE2>();
            if (runLength >= capacity) {
                const int64_t offset = runLength == total ?
                    first * columnStride : Offset(first, reduceDims);
                CopyColumns(rawIn, base + offset, n, pitch, rows);
            } else {
                for (int i = 0; i < rows; i += static_cast<int>(runLength)) {
                    CopyColumns(rawIn[i * pitch], base + Offset(first + i, reduceDims),
                        n, pitch, static_cast<int>(runLength));
                }
            }
            Fence<HardEvent::MTE2_V>();
            ConvertInput(rawIn, rows * pitch);
            FoldColumns<true>(rows, pitch);
            if (first != 0) {
                Max(v, v, a, n);
                PipeBarrier<PIPE_V>();
            }
            // A prefix of only -infinity must contribute zero when a later
            // batch is finite. Clamp the shift in b, preserving the true max.
            Maxs(b, v, -__FLT_MAX__, n);
            PipeBarrier<PIPE_V>();
            if (first != 0) {
                Sub(m, a, b, n);
                PipeBarrier<PIPE_V>();
                Exp(m, m, n);
                PipeBarrier<PIPE_V>();
                Mul(s, s, m, n);
            }
            Muls(a, v, 1.0f, n);
            PipeBarrier<PIPE_V>();
            ConvertInput(rawIn, rows * pitch);
            ShiftColumns(rows, pitch, n, b);
            FoldColumns<false>(rows, pitch);
            if (first == 0) Muls(s, v, 1.0f, n);
            else Add(s, s, v, n);
            PipeBarrier<PIPE_V>();
            first += rows;
        }
        if constexpr (!Partial) {
            Muls(m, a, 1.0f, n);
            PipeBarrier<PIPE_V>();
            FinishBatch(out, n);
        }
    }

    // Consecutive lanes are independent outputs with a common reduction schedule.
    __aicore__ inline void ReduceColumns(int64_t base, int64_t out, int n)
    {
        // Each GM burst takes n elements and occupies a whole number of 32-byte UB blocks.
        constexpr int align = 32 / sizeof(T);
        constexpr int64_t maxSourceGap = 0xffffffffULL / sizeof(T);
        constexpr int64_t maxBurstCount = REDUCE_LOG_SUM_EXP_MAX_DMA_ROWS;
        const int pitch = (n + align - 1) / align * align;
        const int64_t capacity = t->ubFactor / pitch;
        const int64_t rowsPerCopy = columnStride - n > maxSourceGap ? 1 :
            (capacity < maxBurstCount ? capacity : maxBurstCount);
        const bool reuseRaw = columnRows == reduceCount && reduceCount <= rowsPerCopy;
        const int fit = static_cast<int>(2 * t->ubFactor / pitch);
        const int streamRows = fit < maxBurstCount ? fit : static_cast<int>(maxBurstCount);
        if (!reuseRaw && columnStride - n <= maxSourceGap && CanStreamColumns(streamRows)) {
            StreamColumns(base, out, n, pitch, streamRows);
            return;
        }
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
    LocalTensor<T> rawIn, rawOut;
    GlobalTensor<T> input, output;
    LocalTensor<float> v, m, s, a, b;
    LocalTensor<uint8_t> finite;
};
} // namespace NsReduceLogSumExp
#endif
