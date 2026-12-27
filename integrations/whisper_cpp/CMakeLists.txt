cmake_minimum_required(VERSION 3.24)
project(wmk_whisper_cpp LANGUAGES C CXX CUDA)
find_package(CUDAToolkit REQUIRED)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_CUDA_ARCHITECTURES STREQUAL "120")
    message(FATAL_ERROR "This development control requires Linux and -DCMAKE_CUDA_ARCHITECTURES=120")
endif()

# Link the pinned ggml and whisper into the hashed worker, not a system libwhisper.
set(BUILD_SHARED_LIBS OFF CACHE BOOL "")
set(WHISPER_BUILD_IS_DEV OFF CACHE BOOL "")
set(GGML_CUDA ON CACHE BOOL "")
set(GGML_CUDA_FA ON CACHE BOOL "")
set(GGML_CUDA_FA_QUANTS f16-f16 CACHE STRING "")
set(GGML_CUDA_NCCL OFF CACHE BOOL "")
add_subdirectory("${WHISPER_CPP}" upstream EXCLUDE_FROM_ALL)

# The same file decoder as the CLI (miniaudio; no FFmpeg fallback).
add_executable(wmk-whisper-cpp driver.cpp "${WHISPER_CPP}/examples/common-whisper.cpp")
target_include_directories(wmk-whisper-cpp PRIVATE "${WHISPER_CPP}/examples")
target_compile_features(wmk-whisper-cpp PRIVATE cxx_std_17)
target_link_libraries(wmk-whisper-cpp PRIVATE whisper CUDA::cudart ${CMAKE_DL_LIBS})
