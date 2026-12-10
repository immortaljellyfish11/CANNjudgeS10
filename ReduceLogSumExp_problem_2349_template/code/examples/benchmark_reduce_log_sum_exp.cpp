#include "sample_support.h"
#include "aclnn_reduce_log_sum_exp.h"
#include <cmath>
#include <iomanip>
#include <memory>
#include <numeric>
#include <sstream>

static std::vector<int64_t> parseDims(const std::string& text)
{
    std::vector<int64_t> dims;
    if (text == "-") return dims;
    std::istringstream input(text);
    std::string field;
    while (std::getline(input, field, ',')) dims.push_back(std::stoll(field));
    return dims;
}

static size_t elements(const std::vector<int64_t>& dims)
{
    return std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<size_t>());
}

struct DeviceTimer {
    aclrtStream stream{}, release{};
    aclrtNotify gate{};
    aclrtEvent start{}, stop{};

    DeviceTimer() {
        check(aclrtCreateStream(&stream));
        check(aclrtCreateStream(&release));
        check(aclrtCreateNotify(&gate, 0));
        check(aclrtCreateEvent(&start));
        check(aclrtCreateEvent(&stop));
    }
    ~DeviceTimer() {
        aclrtDestroyEvent(stop);
        aclrtDestroyEvent(start);
        aclrtDestroyNotify(gate);
        aclrtDestroyStream(release);
        aclrtDestroyStream(stream);
    }
    float measure(void* workspace, uint64_t bytes, aclOpExecutor* executor) {
        // Queue both timestamp tasks before releasing the measuring stream. In
        // particular, the device cannot idle between start and host submission.
        check(aclrtWaitAndResetNotify(gate, stream, 30000));
        check(aclrtRecordEvent(start, stream));
        const auto rc = aclnnReduceLogSumExp(workspace, bytes, executor, stream);
        const auto endRc = aclrtRecordEvent(stop, stream);
        check(aclrtRecordNotify(gate, release));
        check(rc);
        check(endRc);
        check(aclrtSynchronizeStream(stream));
        float ms = 0;
        check(aclrtEventElapsedTime(&ms, start, stop));
        return 1000.0f * ms;
    }
};

static void benchmark(const std::string& root, const std::string& name, const std::string& dtype,
                      const std::string& xs, const std::string& ax, const std::string& ys,
                      int warmup, int repeats, DeviceTimer& timer)
{
    const auto type = dtype == "float32" ? ACL_FLOAT : (dtype == "float16" ? ACL_FLOAT16 : ACL_BF16);
    const size_t width = type == ACL_FLOAT ? 4 : 2;
    auto xDims = parseDims(xs), yDims = parseDims(ys), axes = parseDims(ax);
    Tensor x(xDims, type, elements(xDims)*width, "x.bin", true, false, root);
    Tensor y(yDims, type, elements(yDims)*width, "y.bin", false, false, root);
    std::unique_ptr<aclIntArray, decltype(&aclDestroyIntArray)> axis(
        aclCreateIntArray(axes.data(), axes.size()), aclDestroyIntArray);
    if (!axis) throw std::runtime_error("aclCreateIntArray failed");
    void* workspace = nullptr;
    uint64_t capacity = 0;
    std::vector<float> durations;
    for (int i = 0; i < warmup + repeats; ++i) {
        aclOpExecutor* executor = nullptr;
        uint64_t bytes = 0;
        check(aclnnReduceLogSumExpIntArrayGetWorkspaceSize(x.tensor, axis.get(), false, y.tensor, &bytes, &executor));
        if (bytes > capacity) {
            if (workspace) check(aclrtFree(workspace));
            check(aclrtMalloc(&workspace, bytes, ACL_MEM_MALLOC_HUGE_FIRST));
            capacity = bytes;
        }
        if (i < warmup) {
            check(aclnnReduceLogSumExp(workspace, bytes, executor, timer.stream));
            check(aclrtSynchronizeStream(timer.stream));
        } else {
            durations.push_back(timer.measure(workspace, bytes, executor));
        }
    }
    y.save(root);
    if (workspace) check(aclrtFree(workspace));
    std::ofstream raw(root + "/samples_us.txt");
    for (float us : durations) raw << std::setprecision(9) << us << '\n';
    if (!raw) throw std::runtime_error("failed to write raw timings");
    std::sort(durations.begin(), durations.end());
    auto percentile = [&](double p) {
        const double index = (durations.size()-1)*p;
        const size_t lo = static_cast<size_t>(index);
        return durations[lo] + (index-lo)*(durations[static_cast<size_t>(std::ceil(index))]-durations[lo]);
    };
    std::cout << name << ',' << dtype << ',' << repeats << ',' << std::fixed << std::setprecision(3)
              << percentile(0.1) << ',' << percentile(0.5) << ',' << percentile(0.9) << std::endl;
}

int main(int argc, char** argv)
{
    try {
        if (argc != 5) throw std::runtime_error("usage: benchmark MANIFEST DEVICE WARMUP REPEATS");
        const int device = std::stoi(argv[2]), warmup = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
        if (warmup < 1 || repeats < 100) throw std::runtime_error("require warmup >= 1 and repeats >= 100");
        std::ifstream list(argv[1]);
        if (!list) throw std::runtime_error("cannot read manifest");
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        {
            DeviceTimer timer;
            std::string root, name, dtype, xs, ax, ys;
            std::cout << "case,dtype,repeats,p10_us,median_us,p90_us" << std::endl;
            while (list >> root >> name >> dtype >> xs >> ax >> ys)
                benchmark(root, name, dtype, xs, ax, ys, warmup, repeats, timer);
            if (!list.eof()) throw std::runtime_error("invalid manifest");
        }
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
