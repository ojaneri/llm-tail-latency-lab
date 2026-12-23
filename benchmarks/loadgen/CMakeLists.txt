cmake_minimum_required(VERSION 3.16)
project(perflab_loadgen LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CURL REQUIRED)
find_package(Threads REQUIRED)

add_executable(loadgen loadgen.cpp)
target_link_libraries(loadgen PRIVATE CURL::libcurl Threads::Threads)
target_compile_options(loadgen PRIVATE -Wall -Wextra)
