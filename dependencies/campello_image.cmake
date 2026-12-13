cmake_minimum_required(VERSION 3.5.0 FATAL_ERROR)

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/CampelloRendererDeps.cmake)
set(CAMPELLO_RENDERER_IMAGE_VERSION 0.12.1)

# Skip if campello_image target is already defined (e.g., by parent project)
if(TARGET campello_image OR TARGET campello_image::campello_image)
    message(STATUS "campello_image target already exists, skipping FetchContent")
    campello_renderer_alias(campello_image::campello_image campello_image)
    return()
endif()

campello_renderer_find_installed(campello_image ${CAMPELLO_RENDERER_IMAGE_VERSION})
if(campello_image_FOUND)
    return()
endif()

include(FetchContent)

message(STATUS "Fetching campello_image v${CAMPELLO_RENDERER_IMAGE_VERSION} from GitHub")
FetchContent_Declare(
        extern_campello_image
        GIT_REPOSITORY https://github.com/rusoleal/campello_image
        GIT_TAG        v${CAMPELLO_RENDERER_IMAGE_VERSION}
)

if(NOT extern_campello_image_POPULATED)
    FetchContent_GetProperties(extern_campello_image)

    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    FetchContent_Populate(extern_campello_image)
    include_directories(${extern_campello_image_SOURCE_DIR}/inc)
    # Installed with campello_renderer when it installs (a public dependency,
    # or a shared library it loads); otherwise out of `all` and of the install.
    if(CAMPELLO_RENDERER_INSTALL)
        add_subdirectory(${extern_campello_image_SOURCE_DIR} ${extern_campello_image_BINARY_DIR})
    else()
        add_subdirectory(${extern_campello_image_SOURCE_DIR} ${extern_campello_image_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()

campello_renderer_alias(campello_image::campello_image campello_image)
