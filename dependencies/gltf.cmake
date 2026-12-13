cmake_minimum_required(VERSION 3.5.0 FATAL_ERROR)

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/CampelloRendererDeps.cmake)
set(CAMPELLO_RENDERER_GLTF_VERSION 0.13.1)

# Skip if gltf target is already defined (e.g., by parent project)
if(TARGET gltf OR TARGET gltf::gltf)
    message(STATUS "gltf target already exists, skipping FetchContent")
    campello_renderer_alias(gltf::gltf gltf)
    return()
endif()

campello_renderer_find_installed(gltf ${CAMPELLO_RENDERER_GLTF_VERSION})
if(gltf_FOUND)
    return()
endif()

include(FetchContent)

# Use local gltf for rapid iteration, otherwise fetch from GitHub.
set(GLTF_LOCAL_PATH "/Users/rubenleal/Documents/GitHub/gltf")

if(EXISTS "${GLTF_LOCAL_PATH}/CMakeLists.txt")
    message(STATUS "Using local gltf: ${GLTF_LOCAL_PATH}")
    FetchContent_Declare(
            extern_gltf
            SOURCE_DIR ${GLTF_LOCAL_PATH}
    )
else()
    message(STATUS "Fetching gltf v${CAMPELLO_RENDERER_GLTF_VERSION} from GitHub")
    FetchContent_Declare(
            extern_gltf
            GIT_REPOSITORY https://github.com/rusoleal/gltf
            GIT_TAG        v${CAMPELLO_RENDERER_GLTF_VERSION}
    )
endif()

if(NOT extern_gltf_POPULATED)
    FetchContent_GetProperties(extern_gltf)
    
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    FetchContent_Populate(extern_gltf)
    include_directories(${extern_gltf_SOURCE_DIR}/inc)
    # Installed with campello_renderer when it installs (a public dependency,
    # or a shared library it loads); otherwise out of `all` and of the install.
    if(CAMPELLO_RENDERER_INSTALL)
        add_subdirectory(${extern_gltf_SOURCE_DIR} ${extern_gltf_BINARY_DIR})
    else()
        add_subdirectory(${extern_gltf_SOURCE_DIR} ${extern_gltf_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()

campello_renderer_alias(gltf::gltf gltf)
