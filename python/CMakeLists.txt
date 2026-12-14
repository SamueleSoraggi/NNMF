cmake_minimum_required(VERSION 3.18...3.31)
project(${SKBUILD_PROJECT_NAME} LANGUAGES CXX)

find_package(Python 3.12 REQUIRED COMPONENTS Interpreter Development.Module ${SKBUILD_SABI_COMPONENT})

execute_process(
  COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT)
find_package(nanobind CONFIG REQUIRED)

# Eigen comes from the `cmeel-eigen` build requirement (a PyPI wheel with the headers),
# or from a system install (e.g. conda's eigen) if that is found first.
execute_process(
  COMMAND "${Python_EXECUTABLE}" -c "import os, sys; print(';'.join(os.path.join(p, 'cmeel.prefix') for p in sys.path if p))"
  OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE _cmeel_prefixes)
list(APPEND CMAKE_PREFIX_PATH ${_cmeel_prefixes})
find_package(Eigen3 3.4 REQUIRED NO_MODULE)

nanobind_add_module(_core NB_STATIC STABLE_ABI cpp/nnmf_core.cpp)
target_link_libraries(_core PRIVATE Eigen3::Eigen)
target_compile_features(_core PRIVATE cxx_std_17)
target_compile_definitions(_core PRIVATE EIGEN_NO_DEBUG)

# Optional: lets Eigen's matrix products use several threads (OMP_NUM_THREADS).
# MSVC only has OpenMP 2.0, which lacks the `simd` constructs used in the core.
find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND AND NOT MSVC)
  target_link_libraries(_core PRIVATE OpenMP::OpenMP_CXX)
endif()

install(TARGETS _core LIBRARY DESTINATION spatialnnmf)
