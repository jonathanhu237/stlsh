cmake_minimum_required(VERSION 3.20)
project(stlsh CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
set(STLSH_ARCH native CACHE STRING "Value of -march. AVX2 and FMA are required, for example x86-64-v3 for a program that runs on other machines")

find_package(OpenMP REQUIRED)
find_package(Eigen3 REQUIRED NO_MODULE)
find_library(MPFR_LIBRARY mpfr REQUIRED)
find_library(GMP_LIBRARY gmp REQUIRED)
add_compile_options(-march=${STLSH_ARCH} -Wall -Wextra)

# The library: the index and the search with a guarantee.
add_library(stlsh STATIC src/index.cc src/law.cc src/searcher.cc src/batch.cc)
target_include_directories(stlsh PUBLIC include)
target_link_libraries(stlsh PUBLIC OpenMP::OpenMP_CXX PRIVATE Eigen3::Eigen)

# Programs: a command line for data sets and the generator of the threshold tables.
add_executable(stlsh_tool tools/stlsh.cc)
set_target_properties(stlsh_tool PROPERTIES OUTPUT_NAME stlsh)
target_link_libraries(stlsh_tool PRIVATE stlsh)

add_executable(make_tables tools/make_tables.cc)
target_link_libraries(make_tables PRIVATE OpenMP::OpenMP_CXX ${MPFR_LIBRARY} ${GMP_LIBRARY})

# The check of the bound behind the guarantee. It uses the inside of the library.
add_executable(calibrate tools/calibrate.cc)
target_include_directories(calibrate PRIVATE src)
target_link_libraries(calibrate PRIVATE stlsh)

add_executable(example examples/example.cc)
target_link_libraries(example PRIVATE stlsh)

enable_testing()
add_executable(test_search tests/test_search.cc)
target_link_libraries(test_search PRIVATE stlsh)
add_test(NAME tables COMMAND make_tables ${CMAKE_BINARY_DIR}/test-tables --alpha 0.1 count128 count384 count512)
add_test(NAME search COMMAND test_search ${CMAKE_BINARY_DIR}/test-tables)
set_tests_properties(tables PROPERTIES FIXTURES_SETUP tables)
set_tests_properties(search PROPERTIES FIXTURES_REQUIRED tables)
