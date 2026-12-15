cmake_minimum_required(VERSION 3.24...3.27)
set(SKBUILD_PROJECT_NAME "rcabeam")
# Select the local GPU before project() initializes nvcc's default architecture.
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT DEFINED ENV{CUDAARCHS})
  set(CMAKE_CUDA_ARCHITECTURES native)
endif()
project(${SKBUILD_PROJECT_NAME} LANGUAGES CUDA CXX)

# SKBUILD_SABI_COMPONENT adds Development.SABIModule when wheel.py-api asks for the stable ABI.
find_package(Python 3.12 COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT} REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(nanobind CONFIG REQUIRED)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
add_library(rcabeam_core STATIC src/${SKBUILD_PROJECT_NAME}/core.cu src/${SKBUILD_PROJECT_NAME}/ensemble.cu)
target_include_directories(rcabeam_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(rcabeam_core PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo>)
set_target_properties(rcabeam_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

# The stable ABI gives one wheel for every Python from 3.12 on.
nanobind_add_module(_cuda_impl STABLE_ABI NB_STATIC src/${SKBUILD_PROJECT_NAME}/bindings/python.cpp)
# The static runtime leaves the NVIDIA driver as the only CUDA dependency of a wheel.
target_link_libraries(_cuda_impl PRIVATE rcabeam_core CUDA::cudart_static)
target_include_directories(_cuda_impl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CUDAToolkit_INCLUDE_DIRS})

# The C library and header are for native callers building with CMake; wheels ship only the Python module.
if(NOT SKBUILD)
  install(TARGETS rcabeam_core ARCHIVE DESTINATION lib LIBRARY DESTINATION lib)
  install(FILES include/rcabeam.h DESTINATION include)
endif()
install(TARGETS _cuda_impl LIBRARY DESTINATION ${SKBUILD_PROJECT_NAME})
