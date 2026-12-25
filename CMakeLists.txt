cmake_minimum_required(VERSION 3.24)
project(Hyperion LANGUAGES CXX)

option(SPH_ENABLE_CUDA "Build CUDA solver and GPU tests" ON)
option(SPH_DOUBLE "Use double precision" OFF)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED YES)
enable_testing()

add_library(sph_headers INTERFACE)
target_include_directories(sph_headers INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}/include)
# The materials use cuda::std::variant from CCCL, on the CPU as well. CCCL comes
# with the CUDA toolkit since 12.5. Without a toolkit the headers are enough, for
# example from "pip install nvidia-cuda-cccl": -DSPH_CCCL_INCLUDE_DIR=<path>
if(SPH_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
else()
    find_package(CUDAToolkit QUIET)
endif()
find_path(SPH_CCCL_INCLUDE_DIR cuda/std/variant
    HINTS ${CUDAToolkit_INCLUDE_DIRS}
    PATH_SUFFIXES cccl
    DOC "Directory that contains cuda/std/variant")
if(NOT SPH_CCCL_INCLUDE_DIR)
    message(FATAL_ERROR "cuda/std/variant not found. Install CUDA 12.5 or newer, or set SPH_CCCL_INCLUDE_DIR.")
endif()
target_include_directories(sph_headers SYSTEM INTERFACE ${SPH_CCCL_INCLUDE_DIR})
if(MSVC) # CCCL does not support the traditional preprocessor
    target_compile_options(sph_headers INTERFACE
        $<$<COMPILE_LANGUAGE:CXX>:/Zc:preprocessor>
        $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/Zc:preprocessor>)
endif()

if(SPH_DOUBLE)
    target_compile_definitions(sph_headers INTERFACE SPH_DOUBLE=1)
endif()

add_executable(test_math tests/test_math.cpp)
target_link_libraries(test_math PRIVATE sph_headers)
add_test(NAME math COMMAND test_math)

add_executable(test_cli tests/test_cli.cpp src/cli/config.cpp)
target_link_libraries(test_cli PRIVATE sph_headers)
add_test(NAME cli COMMAND test_cli)

add_executable(test_keyword tests/test_keyword.cpp src/io/keyword.cpp src/io/material_cards.cpp)
target_link_libraries(test_keyword PRIVATE sph_headers)
add_test(NAME keyword COMMAND test_keyword)

add_executable(test_materials tests/test_materials.cpp)
target_link_libraries(test_materials PRIVATE sph_headers)
add_test(NAME materials COMMAND test_materials)

add_executable(test_frames tests/test_frames.cpp)
target_link_libraries(test_frames PRIVATE sph_headers)
add_test(NAME frames COMMAND test_frames)

add_executable(test_density_formulations tests/test_density_formulations.cpp)
target_link_libraries(test_density_formulations PRIVATE sph_headers)
add_test(NAME density_formulations COMMAND test_density_formulations)

add_executable(test_vtk tests/test_vtk.cpp)
target_link_libraries(test_vtk PRIVATE sph_headers)
add_test(NAME vtk COMMAND test_vtk)

if(SPH_ENABLE_CUDA)
    add_library(sph STATIC
        src/solver/solver.cu
        src/solver/profiling.cpp
        src/solver/integration_velocity.cu
        src/solver/integration_energy.cu
        src/solver/integration_density.cu
        src/solver/integration_stress.cu
        src/solver/integration_position.cu
        src/solver/check_state.cu
        src/grid/cell_grid.cu
        src/grid/neighbor_list.cu
        src/grid/particle_order.cu
        src/sph/correction.cu
        src/sph/forces.cu
        src/sph/kinematics.cu
        src/materials/material.cu
        src/io/vtk.cpp)
    target_link_libraries(sph PUBLIC sph_headers CUDA::cudart)
    set_target_properties(sph PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)

    add_executable(hyperion src/main.cpp src/cli/config.cpp src/io/keyword.cpp src/io/material_cards.cpp)
    target_link_libraries(hyperion PRIVATE sph)

    add_executable(test_grid tests/test_grid.cpp)
    target_link_libraries(test_grid PRIVATE sph)
    add_test(NAME grid COMMAND test_grid)

    add_executable(test_errors tests/test_errors.cpp)
    target_link_libraries(test_errors PRIVATE sph)
    add_test(NAME errors COMMAND test_errors)

    add_executable(test_simulation tests/test_simulation.cpp)
    target_link_libraries(test_simulation PRIVATE sph)
    add_test(NAME simulation COMMAND test_simulation)

    add_executable(test_impact tests/test_impact.cpp)
    target_link_libraries(test_impact PRIVATE sph)
    add_test(NAME impact COMMAND test_impact)

    set_tests_properties(grid errors simulation impact PROPERTIES SKIP_RETURN_CODE 77)
endif()
