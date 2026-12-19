cmake_minimum_required(VERSION 3.10)
project(voc_ncnn)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# NCNN_ROOT is passed from gradle (-DNCNN_ROOT=...): the unpacked ncnn-XXXX-android-vulkan package
set(ncnn_DIR ${NCNN_ROOT}/${ANDROID_ABI}/lib/cmake/ncnn)
find_package(ncnn REQUIRED)

add_library(voc_ncnn SHARED ncnn_yolo.cpp)
target_link_libraries(voc_ncnn ncnn android log)
