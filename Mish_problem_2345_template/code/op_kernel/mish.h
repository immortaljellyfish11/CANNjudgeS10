#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "mish_tiling_data.h"
#include <type_traits>

namespace NsMish {
using namespace AscendC;

template <typename Element>
using Compute = typename std::conditional<std::is_same<Element, half>::value, half, float>::type;

template <typename Element>
__aicore__ inline void Evaluate(LocalTensor<Element> output, LocalTensor<Element> input,
    LocalTensor<Compute<Element>> scratch, uint32_t stride, uint32_t count, uint32_t expIndex = 0)
{
    using T = Compute<Element>;
    auto exponential = scratch[expIndex];
    auto gate = scratch[stride - expIndex];
    LocalTensor<T> x;
    if constexpr (std::is_same<Element, bfloat16_t>::value) {
        x = scratch[2 * stride];
        Cast(x, input, RoundMode::CAST_NONE, count);
    } else {
        x = input;
    }
    // exp(5) * (exp(5) + 2) fits in half. The gate rounds to one at the cap.
    constexpr float cap = std::is_same<T, half>::value ? 5.0f : 10.0f;
    SetMaskCount();
    SetVectorMask<T>(0, count);
    const UnaryRepeatParams unary;
    const BinaryRepeatParams binary;
    Mins<T, false>(exponential, x, static_cast<T>(cap), MASK_PLACEHOLDER, 1, unary);
    Exp<T, false>(exponential, exponential, MASK_PLACEHOLDER, 1, unary);
    Adds<T, false>(gate, exponential, static_cast<T>(2), MASK_PLACEHOLDER, 1, unary);
    Mul<T, false>(gate, gate, exponential, MASK_PLACEHOLDER, 1, binary);
    Adds<T, false>(exponential, gate, static_cast<T>(2), MASK_PLACEHOLDER, 1, unary);
    Div<T, false>(gate, gate, exponential, MASK_PLACEHOLDER, 1, binary);
    if constexpr (std::is_same<Element, bfloat16_t>::value) {
        Mul<T, false>(gate, gate, x, MASK_PLACEHOLDER, 1, binary);
    } else {
        Mul<T, false>(output, x, gate, MASK_PLACEHOLDER, 1, binary);
    }
    SetMaskNorm();
    ResetMask();
    if constexpr (std::is_same<Element, bfloat16_t>::value) {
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
    using T = Compute<Element>;
    // Each fixed slot starts on a 512-byte boundary. Opposite input phases
    // keep the two sources of Mul and Div in different UB bank groups.
    constexpr uint32_t capacity = std::is_same<Element, half>::value ? 24064 : 12032;
    constexpr uint32_t typedBytes = capacity * sizeof(Element);
    constexpr uint32_t stride = capacity + 256 / sizeof(T);
    constexpr uint32_t slices = std::is_same<Element, bfloat16_t>::value ? 3 : 2;
    LocalTensor<Element> input(TPosition::VECIN, 0, capacity);
    LocalTensor<Element> output(TPosition::VECOUT, typedBytes, capacity);
    LocalTensor<T> scratch(TPosition::VECCALC, 2 * typedBytes, slices * stride);
    ReadTile(input, source, count);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
    Evaluate(output, input, scratch, stride, count);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WriteTile(dest, output, count);
}

template <typename Element>
__aicore__ inline void StreamTiles(GlobalTensor<Element> dest, GlobalTensor<Element> source,
    int64_t length, uint32_t tile)
{
    using T = Compute<Element>;
    constexpr uint32_t slices = std::is_same<Element, bfloat16_t>::value ? 3 : 2;
    constexpr uint32_t padding = std::is_same<Element, float>::value ? 0 : 256 / sizeof(T);
    const uint32_t stride = tile + padding;
    const uint32_t pairBytes = 2 * tile * sizeof(Element);
    LocalTensor<Element> inputs(TPosition::VECIN, 0, 2 * tile);
    LocalTensor<Element> outputs(TPosition::VECOUT, pairBytes, 2 * tile);
    LocalTensor<T> scratch(TPosition::VECCALC, 2 * pairBytes, slices * stride);

    ReadTile(inputs, source, tile);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    event_t slot = EVENT_ID0;
    for (int64_t offset = 0; offset < length; offset += tile) {
        const int64_t remaining = length - offset;
        const uint32_t count = remaining < tile ? static_cast<uint32_t>(remaining) : tile;
        const uint32_t index = slot == EVENT_ID0 ? 0 : tile;
        const event_t nextSlot = slot == EVENT_ID0 ? EVENT_ID1 : EVENT_ID0;
        if (remaining > tile) {
            if (offset != 0) {
                WaitFlag<HardEvent::V_MTE2>(nextSlot);
            }
            const int64_t next = remaining - tile;
            ReadTile(inputs[tile - index], source[offset + tile], next < tile ? static_cast<uint32_t>(next) : tile);
            SetFlag<HardEvent::MTE2_V>(nextSlot);
        }
        WaitFlag<HardEvent::MTE2_V>(slot);
        if (offset >= 2 * tile) {
            WaitFlag<HardEvent::MTE3_V>(slot);
        }
        // Keep the two sources of the final multiply in opposite 256-byte phases.
        const uint32_t expIndex = std::is_same<Element, float>::value ? index : 0;
        Evaluate(outputs[index], inputs[index], scratch, stride, count, expIndex);
        // Only a later visit to this slot needs the two reuse events.
        const bool reuse = remaining > 2 * tile;
        if (reuse) {
            SetFlag<HardEvent::V_MTE2>(slot);
        }
        SetFlag<HardEvent::V_MTE3>(slot);
        WaitFlag<HardEvent::V_MTE3>(slot);
        WriteTile(dest[offset], outputs[index], count);
        if (reuse) {
            SetFlag<HardEvent::MTE3_V>(slot);
        }
        slot = nextSlot;
    }
}

template <typename Element>
__aicore__ inline void Run(GM_ADDR input, GM_ADDR output, const MishTilingData& data)
{
    const int64_t index = GetBlockIdx();
    int64_t assigned = data.blockFactor;
    int64_t start = index * assigned;
    if constexpr (std::is_same<Element, float>::value) {
        if (assigned < 0) {
            // Sum the preceding lengths of the arithmetic progression.
            const int64_t first = -assigned;
            const int64_t step = data.ubFactor;
            start = index * first - index * (index - 1) / 2 * step;
            assigned = first - index * step;
        }
    }
    const int64_t remaining = data.totalNum - start;
    if (remaining <= 0) {
        return;
    }
    const int64_t length = remaining < assigned ? remaining : assigned;
    GlobalTensor<Element> source;
    GlobalTensor<Element> dest;
    source.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(input) + start, length);
    dest.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(output) + start, length);
    int64_t tile = data.ubFactor;
    if (tile < 0) {
        const int64_t encoded = -tile;
        const bool retainInput = (encoded & 1) != 0;
        tile = encoded & ~int64_t{1};
        if (!retainInput) {
            source.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        dest.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
    }
    constexpr int64_t singleCapacity = std::is_same<Element, half>::value ? 24064 : 12032;
    if (length <= singleCapacity) {
        SingleTile(dest, source, static_cast<uint32_t>(length));
    } else {
        StreamTiles(dest, source, length, static_cast<uint32_t>(tile));
    }
}
}
#endif
