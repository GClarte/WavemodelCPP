cmake_minimum_required(VERSION 3.20)

set(PROJ wavemodel)
project(wavemodel LANGUAGES CXX)



# ---------------------------------------------------------------------------
# C++ standard
# ---------------------------------------------------------------------------

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

set(EIGEN_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/eigen")

# ---------------------------------------------------------------------------
# Target
# ---------------------------------------------------------------------------

add_executable(${PROJ}
    src/main.cpp
)

target_include_directories(${PROJ}
    PRIVATE
        ${EIGEN_DIR}
        ${CMAKE_CURRENT_SOURCE_DIR}/include
)