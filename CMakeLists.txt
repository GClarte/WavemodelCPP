cmake_minimum_required(VERSION 3.16)
project(WaveModel LANGUAGES CXX)

# ---- options --------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

# ---- dependencies ---------------------------------------------------------
# Eigen: prefer an installed config; fall back to EIGEN_INCLUDE_DIR / $HOME/eigen.
find_package(Eigen3 3.3 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
  if(DEFINED ENV{EIGEN_INCLUDE_DIR})
    set(EIGEN_INCLUDE_DIR "$ENV{EIGEN_INCLUDE_DIR}")
  else()
    set(EIGEN_INCLUDE_DIR "$ENV{HOME}/eigen")
  endif()
  message(STATUS "Eigen3 config not found; using header path: ${EIGEN_INCLUDE_DIR}")
endif()

find_package(OpenMP REQUIRED)

# ---- helper to configure a target -----------------------------------------
function(add_wavemodel_target name src)
  add_executable(${name} ${src})
  if(Eigen3_FOUND)
    target_link_libraries(${name} PRIVATE Eigen3::Eigen)
  else()
    target_include_directories(${name} PRIVATE ${EIGEN_INCLUDE_DIR})
  endif()
  target_link_libraries(${name} PRIVATE OpenMP::OpenMP_CXX)
endfunction()

# ---- targets --------------------------------------------------------------
add_wavemodel_target(wavemodel     Wavemodel_full.cpp)
add_wavemodel_target(wavemodel_SS  Wavemodel_SS.cpp)

