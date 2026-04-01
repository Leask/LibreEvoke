cmake_minimum_required(VERSION 3.20)

project(psql_bm25s LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)

add_library(
    psql_bm25s_core
    STATIC
    src/psql_bm25s_core.c
    src/psql_bm25s_query.c
    src/psql_bm25s_stem.c
    src/psql_bm25s_storage.c
    src/psql_bm25s_text.c
)
target_include_directories(psql_bm25s_core PUBLIC src)
target_compile_options(
    psql_bm25s_core
    PRIVATE
    -Wall
    -Wextra
    -Wpedantic
)
if(NOT WIN32)
    target_link_libraries(psql_bm25s_core PUBLIC m)
endif()

add_executable(psql_bm25s_unit_tests tests/test_main.c)
target_link_libraries(psql_bm25s_unit_tests PRIVATE psql_bm25s_core)
target_include_directories(psql_bm25s_unit_tests PRIVATE src)

add_executable(psql_bm25s_simd_bench tests/benchmark_simd.c)
target_link_libraries(psql_bm25s_simd_bench PRIVATE psql_bm25s_core)
target_include_directories(psql_bm25s_simd_bench PRIVATE src)

enable_testing()
add_test(NAME psql_bm25s_unit_tests COMMAND psql_bm25s_unit_tests)
