file(GLOB host_ops_def_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/*def.cpp
)

file(GLOB host_ops_infershape_srcs
    ${CMAKE_CURRENT_SOURCE_DIR}/*_infershape.cpp
)

set(host_ops_tiling_srcs)
file(GLOB TILING_FILES ${CMAKE_CURRENT_SOURCE_DIR}/*tiling.cpp)
list(APPEND host_ops_tiling_srcs ${TILING_FILES})

set(host_ops_srcs
    ${host_ops_def_srcs}
    ${host_ops_infershape_srcs}
    ${host_ops_tiling_srcs}
)

npu_op_code_gen(
    JOBS ${CANNJUDGE_COMPILE_JOBS}
    SRC ${host_ops_srcs}
    PACKAGE ${package_name}
    OUT_DIR ${ASCEND_AUTOGEN_PATH}
    COMPILE_OPTIONS
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/tiling
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/base
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/exe_graph
        -I$ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/graph
)

# ValueDepend adds an IntArray entry point. Preserve the template's tensor ABI.
foreach(generated_file aclnn_reduce_log_sum_exp.cpp aclnn_reduce_log_sum_exp.h)
    set(api_file "${ASCEND_AUTOGEN_PATH}/${generated_file}")
    file(READ "${api_file}" api_source)
    string(REPLACE "aclnnReduceLogSumExpGetWorkspaceSize" "aclnnReduceLogSumExpIntArrayGetWorkspaceSize" api_source "${api_source}")
    string(REPLACE "aclnnReduceLogSumExpTensorGetWorkspaceSize" "aclnnReduceLogSumExpGetWorkspaceSize" api_source "${api_source}")
    file(WRITE "${api_file}" "${api_source}")
endforeach()

npu_op_library(cust_optiling TILING
    ${host_ops_srcs}
)

target_include_directories(cust_optiling PRIVATE
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/base
)

set(op_api_dir ${CMAKE_CURRENT_SOURCE_DIR}/../op_api)
set(generated_api "${ASCEND_AUTOGEN_PATH}/aclnn_reduce_log_sum_exp.cpp")
set_source_files_properties("${generated_api}" PROPERTIES COMPILE_DEFINITIONS
    "aclnnReduceLogSumExpGetWorkspaceSize=aclnnReduceLogSumExpGeneratedTensorGetWorkspaceSize;aclnnReduceLogSumExp=aclnnReduceLogSumExpGeneratedExecute")
set(op_api_srcs "${generated_api}" "${op_api_dir}/tensor_axes.cpp")

npu_op_library(cust_opapi ACLNN
    ${op_api_srcs}
)

target_include_directories(cust_opapi PRIVATE
    ${ASCEND_AUTOGEN_PATH}
    ${op_api_dir}
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include/aclnn
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/base
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/aicpu
)

target_compile_options(cust_opapi PRIVATE -UACLNN_WITH_BINARY)

file(GLOB proto_src ${ASCEND_AUTOGEN_PATH}/op_proto.cc)
set_source_files_properties(${proto_src} PROPERTIES GENERATED TRUE)

npu_op_library(cust_op_proto GRAPH
    ${host_ops_srcs}
    ${proto_src}
)

target_include_directories(cust_op_proto PRIVATE
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include/tiling
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/op_common
    $ENV{ASCEND_HOME_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/pkg_inc/base
)

npu_op_package_add(${package_name}
    LIBRARY
        cust_optiling
        cust_op_proto
        cust_opapi
)

# Install hand-written op_api headers into RUN package
if(EXISTS ${op_api_dir} AND IS_DIRECTORY ${op_api_dir})
    file(GLOB op_api_aclnn_headers ${op_api_dir}/aclnn_*.h ${op_api_dir}/acl_*.h)
    if(op_api_aclnn_headers)
        npu_op_package_add(${package_name}
            FILES ${op_api_aclnn_headers}
            TYPE ACLNN
        )
    endif()
endif()
