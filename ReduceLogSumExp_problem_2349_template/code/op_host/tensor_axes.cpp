#include "aclnn_reduce_log_sum_exp.h"
#include "acl/acl.h"
#include "opdev/common_types.h"
#include <array>
#include <memory>
#include <mutex>
#include <unordered_map>

extern "C" aclnnStatus aclnnReduceLogSumExpGeneratedExecute(void*, uint64_t, aclOpExecutor*, aclrtStream);

namespace {
constexpr aclnnStatus kInvalid = 161002;
struct AxesLease {
    std::array<int64_t, 8> values{};
    aclIntArray* array = nullptr;
    ~AxesLease() { if (array) aclDestroyIntArray(array); }
};
std::mutex leaseMutex;
std::unordered_map<aclOpExecutor*, std::unique_ptr<AxesLease>> pending;

aclnnStatus CopyAxes(const aclTensor* axes, AxesLease& lease)
{
    const auto& shape = axes->GetViewShape();
    if (shape.GetDimNum() != 1 || shape.GetDim(0) < 0 || shape.GetDim(0) > 8) return kInvalid;
    const size_t n = static_cast<size_t>(shape.GetDim(0));
    aclDataType dtype;
    if (aclGetDataType(axes, &dtype) != 0 || dtype != ACL_INT32) return kInvalid;
    if (n) {
        void* addr = nullptr;
        int64_t offset = 0;
        if (aclGetRawTensorAddr(axes, &addr) || !addr || aclGetViewOffset(axes, &offset)) return kInvalid;
        const int64_t stride = axes->GetViewStrides()[0];
        const int64_t storageSize = axes->GetStorageShape().GetShapeSize();
        if (offset < 0 || offset >= storageSize || stride < 0 ||
            (n > 1 && stride > (storageSize - 1 - offset) / static_cast<int64_t>(n - 1))) return kInvalid;
        const int32_t* src = static_cast<const int32_t*>(addr) + offset;
        std::array<int32_t, 8> host{};
        if (stride == 1) {
            const aclError rc = aclrtMemcpy(host.data(), sizeof(host), src, n*sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
            if (rc) return rc;
        } else {
            for (size_t i = 0; i < n; ++i) {
                const aclError rc = aclrtMemcpy(&host[i], sizeof(int32_t), src+i*stride, sizeof(int32_t), ACL_MEMCPY_DEVICE_TO_HOST);
                if (rc) return rc;
            }
        }
        for (size_t i = 0; i < n; ++i) lease.values[i] = host[i];
    }
    lease.array = aclCreateIntArray(lease.values.data(), n);
    return lease.array ? 0 : kInvalid;
}
}

extern "C" aclnnStatus aclnnReduceLogSumExpGetWorkspaceSize(const aclTensor* x, const aclTensor* axes,
    bool keep, const aclTensor* y, uint64_t* workspaceSize, aclOpExecutor** executor)
{
    if (!x || !axes || !y || !workspaceSize || !executor) return kInvalid;
    auto lease = std::unique_ptr<AxesLease>(new AxesLease());
    const aclnnStatus copyStatus = CopyAxes(axes, *lease);
    if (copyStatus) return copyStatus;
    const aclnnStatus status = aclnnReduceLogSumExpIntArrayGetWorkspaceSize(
        x, lease->array, keep, y, workspaceSize, executor);
    if (status) return status;
    std::lock_guard<std::mutex> lock(leaseMutex);
    return pending.emplace(*executor, std::move(lease)).second ? 0 : kInvalid;
}

extern "C" aclnnStatus aclnnReduceLogSumExp(void* workspace, uint64_t size, aclOpExecutor* executor, aclrtStream stream)
{
    std::unique_ptr<AxesLease> lease;
    {
        std::lock_guard<std::mutex> lock(leaseMutex);
        auto it = pending.find(executor);
        if (it != pending.end()) {
            lease = std::move(it->second);
            pending.erase(it);
        }
    }
    const aclnnStatus rc = aclnnReduceLogSumExpGeneratedExecute(workspace, size, executor, stream);
    // Tensor entry owns both the array and its source until all queued stream work completes.
    if (lease) {
        const aclError sync = aclrtSynchronizeStream(stream);
        return rc ? rc : sync;
    }
    return rc;
}
