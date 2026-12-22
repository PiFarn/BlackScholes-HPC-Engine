cmake_minimum_required(VERSION 3.18)
project(BlackScholesHPC VERSION 1.0.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

if(MSVC)
    add_compile_options(/O2 /arch:AVX2 /W4)
else()
    add_compile_options(-O3 -march=native -Wall -Wextra -Wpedantic)
    # Enable parallel LTO on GCC/Clang to speed up linking and avoid lto-wrapper warnings
    add_link_options(-flto=auto)
endif()

# Disable pybind11 automatic LTO (handled cleanly by -flto=auto above)
set(PYBIND11_LTO_CXX_FLAGS "" CACHE STRING "" FORCE)
set(PYBIND11_LTO_LINKER_FLAGS "" CACHE STRING "" FORCE)

include(FetchContent)
FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11.git
/PiFarn/BlackScholes-HPC-Engine
    GIT_TAG        v2.13.6
)
FetchContent_MakeAvailable(pybind11)

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

pybind11_add_module(bs_hpc NO_EXTRAS
    src/pde_solver.cpp
    src/mc_engine.cpp
    src/exotics.cpp
    src/heston.cpp
    src/bindings.cpp
)

find_package(Threads REQUIRED)
target_link_libraries(bs_hpc PRIVATE Threads::Threads)

