#ifndef MISH_H
#define MISH_H

#include "kernel_operator.h"
#include "mish_tiling_data.h"
#include <type_traits>

namespace NsMish {
using namespace AscendC;

template <typename Element>
class Mish {
public:
    __aicore__ inline void Run(GM_ADDR input, GM_ADDR output, const MishTilingData& data)
    {
        const int64_t start = static_cast<int64_t>(GetBlockIdx()) * data.blockFactor;
        const int64_t remaining = data.totalNum - start;
        if (remaining <= 0) {
            return;
        }
        const int64_t length = remaining < data.blockFactor ? remaining : data.blockFactor;
        const uint32_t tile = static_cast<uint32_t>(data.ubFactor);
        const uint32_t capacity = (tile + 63u) / 64u * 64u;
        inputGm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(input) + start, length);
        outputGm.SetGlobalBuffer(reinterpret_cast<__gm__ Element*>(output) + start, length);
        pipe.InitBuffer(inputQueue, 2, capacity * sizeof(Element));
        pipe.InitBuffer(outputQueue, 2, capacity * sizeof(Element));
        pipe.InitBuffer(exponentialBuffer, capacity * sizeof(float));
        pipe.InitBuffer(gateBuffer, capacity * sizeof(float));
        if constexpr (!std::is_same<Element, float>::value) {
            pipe.InitBuffer(wideBuffer, capacity * sizeof(float));
        }
        for (int64_t offset = 0; offset < length; offset += tile) {
            const uint32_t count = length - offset < tile ? static_cast<uint32_t>(length - offset) : tile;
            CopyIn(offset, count);
            Compute(count);
            CopyOut(offset, count);
        }
    }

private:
    __aicore__ inline void CopyIn(int64_t offset, uint32_t count)
    {
        auto local = inputQueue.AllocTensor<Element>();
        const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
        const DataCopyPadExtParams<Element> pad{false, 0, 0, 0};
        DataCopyPad(local, inputGm[offset], params, pad);
        inputQueue.EnQue(local);
    }

    __aicore__ inline void Compute(uint32_t count)
    {
        auto input = inputQueue.DeQue<Element>();
        auto output = outputQueue.AllocTensor<Element>();
        LocalTensor<float> wide;
        if constexpr (std::is_same<Element, float>::value) {
            wide = input;
        } else {
            wide = wideBuffer.Get<float>();
            Cast(wide, input, RoundMode::CAST_NONE, count);
        }
        auto exponential = exponentialBuffer.Get<float>();
        auto gate = gateBuffer.Get<float>();
        Mins(exponential, wide, 10.0f, count);
        Exp(exponential, exponential, count);
        Adds(gate, exponential, 2.0f, count);
        Mul(gate, gate, exponential, count);
        Adds(exponential, gate, 2.0f, count);
        Div(gate, gate, exponential, count);
        if constexpr (std::is_same<Element, float>::value) {
            Mul(output, wide, gate, count);
        } else {
            Mul(gate, gate, wide, count);
            Cast(output, gate, RoundMode::CAST_RINT, count);
        }
        outputQueue.EnQue(output);
        inputQueue.FreeTensor(input);
    }

    __aicore__ inline void CopyOut(int64_t offset, uint32_t count)
    {
        auto local = outputQueue.DeQue<Element>();
        const DataCopyExtParams params{1, static_cast<uint32_t>(count * sizeof(Element)), 0, 0, 0};
        DataCopyPad(outputGm[offset], local, params);
        outputQueue.FreeTensor(local);
    }

    TPipe pipe;
    TQue<QuePosition::VECIN, 2> inputQueue;
    TQue<QuePosition::VECOUT, 2> outputQueue;
    TBuf<QuePosition::VECCALC> wideBuffer;
    TBuf<QuePosition::VECCALC> exponentialBuffer;
    TBuf<QuePosition::VECCALC> gateBuffer;
    GlobalTensor<Element> inputGm;
    GlobalTensor<Element> outputGm;
};
}
#endif
