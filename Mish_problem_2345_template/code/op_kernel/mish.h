#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "mish_tiling_data.h"
#include <type_traits>

namespace NsMish {
using namespace AscendC;

template <typename Element>
__aicore__ inline void Evaluate(LocalTensor<Element> output, LocalTensor<Element> input,
    LocalTensor<float> wide, LocalTensor<float> exponential, LocalTensor<float> gate, uint32_t count)
{
    if constexpr (std::is_same<Element, float>::value) {
        wide = input;
    } else {
        Cast(wide, input, RoundMode::CAST_NONE, count);
    }
    SetMaskCount();
    SetVectorMask<float>(0, count);
    const UnaryRepeatParams unary;
    const BinaryRepeatParams binary;
    Mins<float, false>(exponential, wide, 10.0f, MASK_PLACEHOLDER, 1, unary);
    Exp<float, false>(exponential, exponential, MASK_PLACEHOLDER, 1, unary);
    Adds<float, false>(gate, exponential, 2.0f, MASK_PLACEHOLDER, 1, unary);
    Mul<float, false>(gate, gate, exponential, MASK_PLACEHOLDER, 1, binary);
    Adds<float, false>(exponential, gate, 2.0f, MASK_PLACEHOLDER, 1, unary);
    Div<float, false>(gate, gate, exponential, MASK_PLACEHOLDER, 1, binary);
    if constexpr (std::is_same<Element, float>::value) {
        Mul<float, false>(output, wide, gate, MASK_PLACEHOLDER, 1, binary);
    } else {
        Mul<float, false>(gate, gate, wide, MASK_PLACEHOLDER, 1, binary);
    }
    SetMaskNorm();
    ResetMask();
    if constexpr (!std::is_same<Element, float>::value) {
        Cast(output, gate, RoundMode::CAST_RINT, count);
    }
}

template <typename Element>
__aicore__ inline void ReadTile(LocalTensor<Element> local, GlobalTensor<Element> source, uint32_t count)
{
    const uint32_t bytes = count * sizeof(Element);
    if (bytes % 32 == 0) {
        DataCopy(local, source, count);
    } else {
        const DataCopyExtParams params{1, bytes, 0, 0, 0};
        const DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(local, source, params, pad);
    }
}

template <typename Element>
__aicore__ inline void WriteTile(GlobalTensor<Element> dest, LocalTensor<Element> local, uint32_t count)
{
    const uint32_t bytes = count * sizeof(Element);
    if (bytes % 32 == 0) {
        DataCopy(dest, local, count);
    } else {
        const DataCopyExtParams params{1, bytes, 0, 0, 0};
        DataCopyPad(dest, local, params);
    }
}

template <typename Element>
__aicore__ inline void SingleTile(GlobalTensor<Element> dest, GlobalTensor<Element> source, uint32_t count)
{
    const uint32_t capacity = (count + 63) / 64 * 64;
    const uint32_t typedBytes = capacity * sizeof(Element);
    const uint32_t wideBytes = capacity * sizeof(float);
    LocalTensor<Element> input(TPosition::VECIN, 0, capacity);
    LocalTensor<Element> output(TPosition::VECOUT, typedBytes, capacity);
    LocalTensor<float> exponential(TPosition::VECCALC, 2 * typedBytes, capacity);
    LocalTensor<float> gate(TPosition::VECCALC, 2 * typedBytes + wideBytes, capacity);
    LocalTensor<float> wide;
    if constexpr (!std::is_same<Element, float>::value) {
        wide = LocalTensor<float>(TPosition::VECCALC, 2 * typedBytes + 2 * wideBytes, capacity);
    }
    ReadTile(input, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Evaluate(output, input, wide, exponential, gate, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WriteTile(dest, output, count);
}

template <typename Element>
class StreamTiles {
public:
    __aicore__ inline void Run(GlobalTensor<Element> dest, GlobalTensor<Element> source, int64_t length, uint32_t tile)
    {
        pipe.InitBuffer(inputQueue, 2, tile * sizeof(Element));
        pipe.InitBuffer(outputQueue, 2, tile * sizeof(Element));
        constexpr uint32_t slices = std::is_same<Element, float>::value ? 2 : 3;
        pipe.InitBuffer(scratch, slices * tile * sizeof(float));
        auto exponential = scratch.Get<float>();
        auto gate = exponential[tile];
        LocalTensor<float> wide;
        if constexpr (!std::is_same<Element, float>::value) {
            wide = exponential[2 * tile];
        }
        Enqueue(source, tile);
        for (int64_t offset = 0; offset < length; offset += tile) {
            const int64_t remaining = length - offset;
            const uint32_t count = remaining < tile ? static_cast<uint32_t>(remaining) : tile;
            if (remaining > tile) {
                const int64_t next = remaining - tile;
                Enqueue(source[offset + tile], next < tile ? static_cast<uint32_t>(next) : tile);
            }
            auto input = inputQueue.DeQue<Element>();
            auto output = outputQueue.AllocTensor<Element>();
            Evaluate(output, input, wide, exponential, gate, count);
            outputQueue.EnQue(output);
            inputQueue.FreeTensor(input);
            auto ready = outputQueue.DeQue<Element>();
            WriteTile(dest[offset], ready, count);
            outputQueue.FreeTensor(ready);
        }
    }

private:
    __aicore__ inline void Enqueue(GlobalTensor<Element> source, uint32_t count)
    {
        auto local = inputQueue.AllocTensor<Element>();
        ReadTile(local, source, count);
        inputQueue.EnQue(local);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> scratch;
};

template <typename Element>
__aicore__ inline void Run(GM_ADDR input, GM_ADDR output, const MishTilingData& data)
{
    const int64_t start = static_cast<int64_t>(GetBlockIdx()) * data.blockFactor;
    const int64_t remaining = data.totalNum - start;
    if (remaining <= 0) {
        return;
    }
    const int64_t length = remaining < data.blockFactor ? remaining : data.blockFactor;
    GlobalTensor<Element> source;
    GlobalTensor<Element> dest;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(input) + start, length);
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(output) + start, length);
    const bool bypassL2 = data.ubFactor < 0;
    const int64_t tile = bypassL2 ? -data.ubFactor : data.ubFactor;
    if (bypassL2) {
        source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        dest.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    if (length <= tile) {
        SingleTile(dest, source, static_cast<uint32_t>(length));
    } else {
        StreamTiles<Element> op;
        op.Run(dest, source, length, static_cast<uint32_t>(tile));
    }
}
}
#endif
