cmake_minimum_required(VERSION 3.5.0 FATAL_ERROR)

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/CampelloRendererDeps.cmake)
set(CAMPELLO_RENDERER_GPU_VERSION 1.0.0)

# Skip if campello_gpu target is already defined (e.g., by parent project)
if(TARGET campello_gpu OR TARGET campello_gpu::campello_gpu)
    message(STATUS "campello_gpu target already exists, skipping FetchContent")
    campello_renderer_alias(campello_gpu::campello_gpu campello_gpu)
    return()
endif()

campello_renderer_find_installed(campello_gpu ${CAMPELLO_RENDERER_GPU_VERSION})
if(campello_gpu_FOUND)
    return()
endif()

message(STATUS "Fetching campello_gpu v${CAMPELLO_RENDERER_GPU_VERSION} from GitHub")
include(FetchContent)
FetchContent_Declare(
        extern_campello_gpu
        GIT_REPOSITORY https://github.com/rusoleal/campello_gpu
        # v1.0.0 by its commit: the tag was moved on its first day, and a build
        # folder that has the first one would keep it. The next version: its tag.
        GIT_TAG        8cd301b61affde441520effcb0cc1ae785837a4a
)

if(NOT extern_campello_gpu_POPULATED)
    FetchContent_GetProperties(extern_campello_gpu)

    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    FetchContent_Populate(extern_campello_gpu)
    include_directories(${extern_campello_gpu_SOURCE_DIR}/inc)
    # Installed with campello_renderer when it installs (a public dependency,
    # or a shared library it loads); otherwise out of `all` and of the install.
    if(CAMPELLO_RENDERER_INSTALL)
        add_subdirectory(${extern_campello_gpu_SOURCE_DIR} ${extern_campello_gpu_BINARY_DIR})
    else()
        add_subdirectory(${extern_campello_gpu_SOURCE_DIR} ${extern_campello_gpu_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()

campello_renderer_alias(campello_gpu::campello_gpu campello_gpu)
