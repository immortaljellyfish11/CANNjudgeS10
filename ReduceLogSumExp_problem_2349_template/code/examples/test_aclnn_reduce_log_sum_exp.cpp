#include "sample_support.h"
#include "aclnn_reduce_log_sum_exp.h"
#include <cstring>
#include <memory>
#include <numeric>
#include <sstream>

static std::vector<int64_t> shapeFrom(const std::string& text)
{
    std::vector<int64_t> shape;
    if (text == "-") return shape;
    std::istringstream in(text);
    std::string dim;
    while (std::getline(in, dim, ',')) shape.push_back(std::stoll(dim));
    return shape;
}

static size_t elements(const std::vector<int64_t>& dims)
{
    return std::accumulate(dims.begin(), dims.end(), size_t{1}, std::multiplies<size_t>());
}

static void runCase(const std::string& root, const std::string& entry, const std::string& dtype,
                    const std::string& xs, int nAxes, const std::string& ys, bool keep, aclrtStream stream)
{
    const auto type = dtype == "float32" ? ACL_FLOAT : (dtype == "float16" ? ACL_FLOAT16 : ACL_BF16);
    const size_t width = type == ACL_FLOAT ? 4 : 2;
    const auto xDims = shapeFrom(xs);
    const auto yDims = shapeFrom(ys);
    Tensor x(xDims, type, elements(xDims)*width, "x.bin", true, false, root);
    Tensor y(yDims, type, elements(yDims)*width, "y.bin", false, false, root);
    std::unique_ptr<Tensor> deviceAxes;
    uint64_t size = 0;
    aclOpExecutor* executor = nullptr;
    if (entry != "tensor") {
        throw std::runtime_error("unsupported axes entry point: " + entry);
    }
    deviceAxes.reset(new Tensor({nAxes}, ACL_INT32, nAxes * sizeof(int32_t), "axes.bin", true, false, root));
    check(aclnnReduceLogSumExpGetWorkspaceSize(x.tensor, deviceAxes->tensor, keep, y.tensor, &size, &executor));
    void* workspace = nullptr;
    if (size) check(aclrtMalloc(&workspace, size, ACL_MEM_MALLOC_HUGE_FIRST));
    check(aclnnReduceLogSumExp(workspace, size, executor, stream));
    check(aclrtSynchronizeStream(stream));
    y.save(root);
    if (workspace) check(aclrtFree(workspace));
}

int main(int argc, char** argv)
{
    try {
        const int device = argc > 2 ? std::stoi(argv[2]) : 0;
        check(aclInit(nullptr));
        check(aclrtSetDevice(device));
        aclrtStream stream;
        check(aclrtCreateStream(&stream));
        if (argc == 4 && std::string(argv[1]) == "--batch") {
            std::ifstream list(argv[3]);
            std::string root, entry, dtype, xs, ys;
            int nAxes, keep;
            if (!list) throw std::runtime_error("manifest open failed");
            while (list >> root >> entry >> dtype >> xs >> nAxes >> ys >> keep) {
                runCase(root, entry, dtype, xs, nAxes, ys, keep, stream);
            }
            if (!list.eof()) throw std::runtime_error("invalid manifest");
        } else {
            const bool custom = argc >= 8;
            runCase(argc > 1 ? argv[1] : "../samples/build", argc == 9 ? argv[8] : "tensor",
                custom ? argv[6] : "float32", custom ? argv[3] : "1", custom ? std::stoi(argv[4]) : 1,
                custom ? argv[5] : "1", custom ? std::stoi(argv[7]) != 0 : true, stream);
        }
        check(aclrtDestroyStream(stream));
        check(aclrtResetDevice(device));
        check(aclFinalize());
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
}
