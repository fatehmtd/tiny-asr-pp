# An installed copy, found the way other projects find it.
cmake_minimum_required(VERSION 3.16)
project(uses_tinyasrpp LANGUAGES C CXX)
find_package(tinyasrpp 0.1 REQUIRED)
add_executable(api ../api.c)
target_link_libraries(api PRIVATE tinyasrpp::tinyasrpp)
enable_testing()
add_test(NAME api COMMAND api)
