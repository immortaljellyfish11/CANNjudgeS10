#include <algorithm>
#include "register/op_def_registry.h"
#include "tiling/platform/platform_ascendc.h"
#include "../op_kernel/mish_tiling_data.h"
#include "../op_kernel/mish_tiling_key.h"

namespace optiling {
namespace {
constexpr int64_t VECTOR_ELEMENTS = 64;
constexpr int64_t MIN_CORE_ELEMENTS = 3072;
constexpr int64_t MAX_TILE_ELEMENTS = 7168;
constexpr int64_t MAX_BYTES_PER_ELEMENT = 28;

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
    const int64_t tileLimit = std::min<int64_t>(MAX_TILE_ELEMENTS,
        ubBytes / MAX_BYTES_PER_ELEMENT / VECTOR_ELEMENTS * VECTOR_ELEMENTS);
    if (total < 1 || total > (int64_t{1} << 31) || availableCores < 1 || tileLimit < VECTOR_ELEMENTS) {
        return ge::GRAPH_FAILED;
    }
    const int64_t requestedCores = std::min(availableCores, CeilDivide(total, MIN_CORE_ELEMENTS));
    const int64_t block = CeilDivide(CeilDivide(total, VECTOR_ELEMENTS), requestedCores) * VECTOR_ELEMENTS;
    data->totalNum = total;
    data->blockFactor = block;
    const int64_t tile = std::min(tileLimit, block);
    context->SetBlockDim(static_cast<uint32_t>(CeilDivide(total, block)));
    uint64_t cacheBytes = 0;
    platform.GetCoreMemSize(platform_ascendc::CoreMemType::L2, cacheBytes);
    const uint64_t elementBytes = desc->GetDataType() == ge::DT_FLOAT ? 4 : 2;
    const uint64_t transferBytes = static_cast<uint64_t>(total) * elementBytes * 2;
    // Preserve the template layout: a negative tile size requests L2 bypass.
    data->ubFactor = (cacheBytes != 0 && transferBytes > cacheBytes) ? -tile : tile;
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
