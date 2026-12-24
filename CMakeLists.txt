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
if(SPH_DOUBLE)
    target_compile_definitions(sph_headers INTERFACE SPH_DOUBLE=1)
endif()

add_executable(test_math tests/test_math.cpp)
target_link_libraries(test_math PRIVATE sph_headers)
add_test(NAME math COMMAND test_math)

add_executable(test_keyword tests/test_keyword.cpp src/io/keyword.cpp src/io/material_cards.cpp)
target_link_libraries(test_keyword PRIVATE sph_headers)
add_test(NAME keyword COMMAND test_keyword)

add_executable(test_materials tests/test_materials.cpp)
target_link_libraries(test_materials PRIVATE sph_headers)
add_test(NAME materials COMMAND test_materials)

add_executable(test_frames tests/test_frames.cpp)
target_link_libraries(test_frames PRIVATE sph_headers)
add_test(NAME frames COMMAND test_frames)

add_executable(test_trace tests/test_trace.cpp)
target_link_libraries(test_trace PRIVATE sph_headers)
add_test(NAME trace COMMAND test_trace)

add_executable(test_density_formulations tests/test_density_formulations.cpp)
target_link_libraries(test_density_formulations PRIVATE sph_headers)
add_test(NAME density_formulations COMMAND test_density_formulations)

add_executable(test_vtk tests/test_vtk.cpp)
target_link_libraries(test_vtk PRIVATE sph_headers)
add_test(NAME vtk COMMAND test_vtk)

if(SPH_ENABLE_CUDA)
    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)

    add_library(sph STATIC
        src/solver/solver.cu
        src/solver/dispatch.cu
        src/solver/profiling.cpp
        src/kernels/sorting.cu
        src/kernels/grid.cu
        src/kernels/neighbors.cu
        src/kernels/correction.cu
        src/kernels/momentum.cu
        src/kernels/viscosity.cu
        src/kernels/thermodynamics.cu
        src/kernels/kinematics.cu
        src/kernels/integration.cu
        src/kernels/trace.cu
        src/kernels/density.cu
        src/materials/pipeline.cu
        src/materials/linear_eos.cu
        src/materials/gruneisen.cu
        src/materials/spall.cu
        src/materials/linear_elastic.cu
        src/materials/johnson_cook.cu
        src/materials/johnson_cook_damage.cu
        src/io/vtk.cpp)
    target_link_libraries(sph PUBLIC sph_headers CUDA::cudart)
    set_target_properties(sph PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED YES)

    add_executable(hyperion src/main.cpp src/io/keyword.cpp src/io/material_cards.cpp)
    target_link_libraries(hyperion PRIVATE sph)

    add_executable(test_grid tests/test_grid.cpp)
    target_link_libraries(test_grid PRIVATE sph)
    add_test(NAME grid COMMAND test_grid)

    add_executable(test_simulation tests/test_simulation.cpp)
    target_link_libraries(test_simulation PRIVATE sph)
    add_test(NAME simulation COMMAND test_simulation)

    add_executable(test_impact tests/test_impact.cpp)
    target_link_libraries(test_impact PRIVATE sph)
    add_test(NAME impact COMMAND test_impact)

    set_tests_properties(grid simulation impact PROPERTIES SKIP_RETURN_CODE 77)
endif()
