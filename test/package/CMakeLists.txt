# Links an app-like library against a release package (package_mobile.sh), with
# every symbol resolved: a library missing from the package fails here.
cmake_minimum_required(VERSION 3.22.1)
project(campello_renderer_package_test CXX)
set(CMAKE_CXX_STANDARD 20)
find_package(campello_renderer CONFIG REQUIRED)
add_library(package_test SHARED main.cpp)
target_link_libraries(package_test PRIVATE campello_renderer::campello_renderer)
if(ANDROID)
    target_link_options(package_test PRIVATE -Wl,--no-undefined)
endif()
