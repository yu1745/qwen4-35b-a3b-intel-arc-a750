cmake_minimum_required(VERSION 3.20)
project(qwen4_engine LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

option(QWEN4_ENABLE_SYCL "Enable Intel Arc A750 SYCL/Level Zero backend" OFF)
set(QWEN4_CPU_ARCH "x86-64-v3" CACHE STRING "CPU target passed to -march")

find_package(OpenMP REQUIRED)

set(ENGINE_COMPILE_FLAGS -O3 -march=${QWEN4_CPU_ARCH} -ffp-contract=fast -Wall -Wextra -Wno-unused-parameter)

if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama.cpp/ggml/CMakeLists.txt")
    message(FATAL_ERROR "Initialize dependencies with git submodule update --init --recursive")
endif()

add_library(qwen4_core STATIC
    src/gguf_loader.cpp
    src/quant.cpp
    src/state.cpp
    src/cpu_ops.cpp
    src/model.cpp
    src/mtp.cpp
    src/moe_bridge.cpp
    src/tokenizer.cpp
    src/media_processor.cpp
    third_party/llama.cpp/src/unicode.cpp
    third_party/llama.cpp/src/unicode-data.cpp
)
target_include_directories(qwen4_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(qwen4_core PRIVATE third_party/llama.cpp/src third_party/llama.cpp/vendor)
target_compile_options(qwen4_core PRIVATE ${ENGINE_COMPILE_FLAGS})
target_link_libraries(qwen4_core PUBLIC OpenMP::OpenMP_CXX pthread m)

add_executable(qwen4_engine src/main.cpp)
add_executable(qwen4_server
    src/chat_tool_protocol.cpp
    src/resource_monitor.cpp
    src/request_store.cpp
    src/server.cpp
    src/serve_session.cpp
    third_party/llama.cpp/vendor/cpp-httplib/httplib.cpp
)
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/src/dashboard.html")
file(READ "${CMAKE_CURRENT_SOURCE_DIR}/src/dashboard.html" QWEN4_DASHBOARD)
file(GENERATE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/qwen4_dashboard.hpp"
     CONTENT "inline constexpr char qwen4_dashboard[] = R\"QWENDASH(${QWEN4_DASHBOARD})QWENDASH\";\n")
target_include_directories(qwen4_server PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
install(TARGETS qwen4_server RUNTIME DESTINATION bin)
target_include_directories(qwen4_server SYSTEM PRIVATE third_party/llama.cpp/vendor)
foreach(QWEN4_APP IN ITEMS qwen4_engine qwen4_server)
    target_compile_options(${QWEN4_APP} PRIVATE ${ENGINE_COMPILE_FLAGS})
    target_link_libraries(${QWEN4_APP} PRIVATE qwen4_core)
endforeach()

if(QWEN4_ENABLE_SYCL)
    set(QWEN4_SYCL_DEVICE "acm-g10" CACHE STRING "Intel GPU target passed to ocloc")
    set(SYCL_AOT_COMP_FLAGS -fsycl -fsycl-targets=spir64_gen)
    set(SYCL_AOT_LINK_FLAGS -fsycl -fsycl-targets=spir64_gen -Xs "-device ${QWEN4_SYCL_DEVICE}")
    get_filename_component(QWEN4_COMPILER_BIN "${CMAKE_CXX_COMPILER}" REALPATH)
    get_filename_component(QWEN4_COMPILER_BIN "${QWEN4_COMPILER_BIN}" DIRECTORY)
    get_filename_component(QWEN4_COMPILER_ROOT "${QWEN4_COMPILER_BIN}" DIRECTORY)
    file(REAL_PATH "${QWEN4_COMPILER_ROOT}/../.." QWEN4_ONEAPI_ROOT)
    # libur_adapter_level_zero.so links against libumf.so.1, which ships in a
    # sibling oneAPI component directory. The adapter is dlopen'ed, so the
    # executable's DT_RUNPATH is not consulted for its dependencies: link UMF
    # directly so it is already resident when the adapter is loaded. Otherwise
    # the Level Zero adapter fails to load and SYCL silently reports no GPU.
    file(GLOB QWEN4_ONEAPI_LIB_DIRS LIST_DIRECTORIES true
         "${QWEN4_ONEAPI_ROOT}/*/*/lib")
    if(DEFINED ENV{ONEAPI_ROOT} AND NOT "$ENV{ONEAPI_ROOT}" STREQUAL "")
        file(GLOB QWEN4_ONEAPI_ENV_LIB_DIRS LIST_DIRECTORIES true "$ENV{ONEAPI_ROOT}/*/*/lib")
        list(PREPEND QWEN4_ONEAPI_LIB_DIRS ${QWEN4_ONEAPI_ENV_LIB_DIRS})
    endif()
    set(QWEN4_SYCL_RUNTIME_LIBS "")
    foreach(QWEN4_RUNTIME_LIB IN ITEMS umf hwloc)
        find_library(QWEN4_FOUND_LIB NAMES ${QWEN4_RUNTIME_LIB}
                     HINTS ${QWEN4_ONEAPI_LIB_DIRS})
        if(QWEN4_FOUND_LIB)
            get_filename_component(QWEN4_FOUND_LIB_DIR "${QWEN4_FOUND_LIB}" DIRECTORY)
            list(APPEND SYCL_AOT_LINK_FLAGS "-Wl,-rpath,${QWEN4_FOUND_LIB_DIR}")
            list(APPEND QWEN4_SYCL_RUNTIME_LIBS "${QWEN4_FOUND_LIB}")
            unset(QWEN4_FOUND_LIB CACHE)
        endif()
    endforeach()
    list(REMOVE_DUPLICATES SYCL_AOT_LINK_FLAGS)

    file(GLOB QWEN4_MKL_INC_DIRS LIST_DIRECTORIES true "${QWEN4_ONEAPI_ROOT}/mkl/*/include")
    file(GLOB QWEN4_MKL_LIB_DIRS LIST_DIRECTORIES true "${QWEN4_ONEAPI_ROOT}/mkl/*/lib")
    find_library(QWEN4_MKL_SYCL_BLAS NAMES mkl_sycl_blas HINTS ${QWEN4_MKL_LIB_DIRS})
    find_library(QWEN4_MKL_INTEL_LP64 NAMES mkl_intel_lp64 HINTS ${QWEN4_MKL_LIB_DIRS})
    find_library(QWEN4_MKL_SEQ NAMES mkl_sequential HINTS ${QWEN4_MKL_LIB_DIRS})
    find_library(QWEN4_MKL_CORE NAMES mkl_core HINTS ${QWEN4_MKL_LIB_DIRS})
    set(QWEN4_MKL_LIBS "")
    if(QWEN4_MKL_SYCL_BLAS AND QWEN4_MKL_INTEL_LP64 AND QWEN4_MKL_SEQ AND QWEN4_MKL_CORE)
        list(APPEND QWEN4_MKL_LIBS ${QWEN4_MKL_SYCL_BLAS} ${QWEN4_MKL_INTEL_LP64} ${QWEN4_MKL_SEQ} ${QWEN4_MKL_CORE})
        get_filename_component(QWEN4_MKL_LIBDIR "${QWEN4_MKL_SYCL_BLAS}" DIRECTORY)
        list(APPEND SYCL_AOT_LINK_FLAGS "-Wl,-rpath,${QWEN4_MKL_LIBDIR}")
    endif()

    add_library(qwen4_gpu OBJECT src/gpu_backend.cpp src/vision_encoder.cpp)
    target_compile_definitions(qwen4_gpu PRIVATE QWEN4_ENABLE_SYCL)
    target_include_directories(qwen4_gpu PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src ${QWEN4_MKL_INC_DIRS})
    target_compile_options(qwen4_gpu PRIVATE ${ENGINE_COMPILE_FLAGS} ${SYCL_AOT_COMP_FLAGS})
    target_link_libraries(qwen4_gpu PUBLIC qwen4_core ze_loader ${QWEN4_MKL_LIBS})

    foreach(QWEN4_APP IN ITEMS qwen4_engine qwen4_server)
        target_compile_definitions(${QWEN4_APP} PRIVATE QWEN4_ENABLE_SYCL)
        target_link_libraries(${QWEN4_APP} PRIVATE qwen4_gpu ${QWEN4_SYCL_RUNTIME_LIBS})
        target_link_options(${QWEN4_APP} PRIVATE ${SYCL_AOT_LINK_FLAGS} "-Wl,-rpath,${QWEN4_COMPILER_ROOT}/lib")
    endforeach()

    add_executable(test_gpu_kernels tests/test_gpu_kernels.cpp)
    target_compile_options(test_gpu_kernels PRIVATE ${ENGINE_COMPILE_FLAGS} ${SYCL_AOT_COMP_FLAGS})
    target_link_libraries(test_gpu_kernels PRIVATE qwen4_core ${QWEN4_SYCL_RUNTIME_LIBS})
    target_link_options(test_gpu_kernels PRIVATE ${SYCL_AOT_LINK_FLAGS} "-Wl,-rpath,${QWEN4_COMPILER_ROOT}/lib")
else()
    target_sources(qwen4_core PRIVATE src/vision_encoder.cpp)
endif()

set(GGML_NATIVE OFF CACHE BOOL "Optimize the ggml reference library for the build machine")
add_subdirectory(third_party/llama.cpp/ggml EXCLUDE_FROM_ALL)
add_executable(test_quant tests/test_quant.cpp)
target_compile_options(test_quant PRIVATE ${ENGINE_COMPILE_FLAGS})
target_link_libraries(test_quant PRIVATE qwen4_core ggml::ggml)

add_executable(test_moe_bridge tests/test_moe_bridge.cpp)
target_compile_options(test_moe_bridge PRIVATE ${ENGINE_COMPILE_FLAGS})
target_link_libraries(test_moe_bridge PRIVATE qwen4_core)
