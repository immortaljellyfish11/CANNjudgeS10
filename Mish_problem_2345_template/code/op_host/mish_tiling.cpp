#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mish_tiling_data.h"
#include "../op_kernel/mish_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t VECTOR_ELEMENTS = 64;
constexpr int64_t FP32_MAX_TILE = 7168;
constexpr int64_t FP16_MAX_TILE = 12288;
constexpr int64_t BF16_MAX_TILE = 8192;

int64_t CeilDivide(int64_t value, int64_t divisor)
{
    return (value + divisor - 1) / divisor;
}

ge::graphStatus MishTilingFunc(gert::TilingContext* context)
{
    const auto* shape = context->GetInputShape(0);
    const auto* desc = context->GetInputDesc(0);
    auto* platformInfo = context->GetPlatformInfo();
    auto* data = context->GetTilingData<MishTilingData>();
    auto* workspace = context->GetWorkspaceSizes(1);
    if (!shape || !desc || !platformInfo || !data || !workspace) {
        return ge::GRAPH_FAILED;
    }

    platform_ascendc::PlatformAscendC platform(platformInfo);
    const int64_t availableCores = platform.GetCoreNumAiv();
    uint64_t ubBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::UB, ubBytes);
    const int64_t total = shape->GetStorageShape().GetShapeSize();
    // Two input and two output slots plus two scratch vectors (three for BF16).
    int64_t tileLimit;
    if (desc->GetDataType() == ge::DT_FLOAT) {
        // Retain the measured FP32 tile and its 256-byte scratch phase on A2.
        tileLimit = std::min<int64_t>(FP32_MAX_TILE, ubBytes / 28);
    } else {
        const bool halfInput = desc->GetDataType() == ge::DT_FLOAT16;
        const uint64_t bytesPerElement = halfInput ? 12 : 20;
        const uint64_t reserve = 1024;
        if (ubBytes <= reserve) {
            return ge::GRAPH_FAILED;
        }
        tileLimit = std::min<int64_t>(halfInput ? FP16_MAX_TILE : BF16_MAX_TILE,
            (ubBytes - reserve) / bytesPerElement);
    }
    tileLimit = tileLimit / VECTOR_ELEMENTS * VECTOR_ELEMENTS;
    if (total < 1 || total > (int64_t{1} << 31) || availableCores < 1 || tileLimit < VECTOR_ELEMENTS) {
        return ge::GRAPH_FAILED;
    }
    // Approximate latency by launchCost * cores + workCost * total / cores.
    // Add a core only while its saved work exceeds the dispatch cost.
    const int64_t dispatchElements = desc->GetDataType() == ge::DT_FLOAT16 ? 1024 : 640;
    const int64_t singleCapacity = desc->GetDataType() == ge::DT_FLOAT16 ? 24064 : 12032;
    int64_t requestedCores = std::min(availableCores, CeilDivide(total, singleCapacity * 2));
    while (requestedCores < availableCores &&
           requestedCores * (requestedCores + 1) * dispatchElements < total) {
        ++requestedCores;
    }
    const int64_t block = CeilDivide(CeilDivide(total, VECTOR_ELEMENTS), requestedCores) * VECTOR_ELEMENTS;
    data->totalNum = total;
    data->blockFactor = block;
    const int64_t tile = std::min(tileLimit, block);
    const int64_t cores = CeilDivide(total, block);
    context->SetBlockDim(static_cast<uint32_t>(cores));
    uint64_t cacheBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, cacheBytes);
    const uint64_t elementBytes = desc->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    const uint64_t inputBytes = static_cast<uint64_t>(total) * elementBytes;
    // Negative sizes bypass output L2. Aligned tiles leave bit 0 free to retain input L2.
    data->ubFactor = tile;
    if (cacheBytes != 0 && inputBytes * 2 > cacheBytes) {
        data->ubFactor = inputBytes <= cacheBytes ? -(tile + 1) : -tile;
    }
    // In a single FP32 tile, earlier blocks can absorb extra work.
    // A multiple of 128 keeps each origin aligned to 64 elements.
    constexpr int64_t step = 384;
    const int64_t delta = (cores - 1) * step / 2;
    if (desc->GetDataType() == ge::DT_FLOAT && cores >= 4 && cores <= 12 &&
        block + delta <= singleCapacity && block - delta >= cores * VECTOR_ELEMENTS &&
        data->ubFactor > 0) {
        // Negative blockFactor denotes the first length; ubFactor holds the decrement.
        data->blockFactor = -(block + delta);
        data->ubFactor = step;
    }
    workspace[0] = 0;

    switch (desc->GetDataType()) {
        case ge::DT_FLOAT16:
            context->SetTilingKey(GET_TPL_TILING_KEY(MISH_FP16));
            break;
        case ge::DT_FLOAT:
            context->SetTilingKey(GET_TPL_TILING_KEY(MISH_FP32));
            break;
        case ge::DT_BF16:
            context->SetTilingKey(GET_TPL_TILING_KEY(MISH_BF16));
            break;
        default:
            return ge::GRAPH_FAILED;
    }
    return ge::GRAPH_SUCCESS;
}

struct MishCompileInfo {};
ge::graphStatus TilingParseForMish(gert::TilingParseContext*)
{
    return ge::GRAPH_SUCCESS;
}
}

IMPL_OP_OPTILING(Mish).Tiling(MishTilingFunc).TilingParse<MishCompileInfo>(TilingParseForMish);
}
