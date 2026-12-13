cmake_minimum_required(VERSION 3.5.0 FATAL_ERROR)

set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

include(${CMAKE_CURRENT_LIST_DIR}/../cmake/CampelloRendererDeps.cmake)
set(CAMPELLO_RENDERER_VECTOR_MATH_VERSION 0.7.0)

# Skip if vector_math target is already defined (e.g., by parent project)
if(TARGET vector_math OR TARGET vector_math::vector_math)
    message(STATUS "vector_math target already exists, skipping FetchContent")
    campello_renderer_alias(vector_math::vector_math vector_math)
    return()
endif()

campello_renderer_find_installed(vector_math ${CAMPELLO_RENDERER_VECTOR_MATH_VERSION})
if(vector_math_FOUND)
    return()
endif()

include(FetchContent)

# Declared explicitly (and included before gltf.cmake, whose own transitive
# vector_math.cmake still pins the older v0.3.5 and guards on `if(TARGET
# vector_math)`) so campello_renderer picks up the Matrix4::lookAt() mirrored-
# camera fix from vector_math v0.6.0 instead of silently inheriting whatever
# older version gltf happens to pin. See Renderer::buildDefaultCameraView()'s
# doc comment in src/campello_renderer.cpp for the bug this fixes upstream.
message(STATUS "Fetching vector_math v${CAMPELLO_RENDERER_VECTOR_MATH_VERSION} from GitHub")
FetchContent_Declare(
        extern_vector_math
        GIT_REPOSITORY https://github.com/rusoleal/vector_math
        GIT_TAG        v${CAMPELLO_RENDERER_VECTOR_MATH_VERSION}
)

if(NOT extern_vector_math_POPULATED)
    FetchContent_GetProperties(extern_vector_math)

    set(CMAKE_POSITION_INDEPENDENT_CODE ON)

    FetchContent_Populate(extern_vector_math)
    include_directories(${extern_vector_math_SOURCE_DIR}/inc)
    # Installed with campello_renderer when it installs (a public dependency,
    # or a shared library it loads); otherwise out of `all` and of the install.
    if(CAMPELLO_RENDERER_INSTALL)
        add_subdirectory(${extern_vector_math_SOURCE_DIR} ${extern_vector_math_BINARY_DIR})
    else()
        add_subdirectory(${extern_vector_math_SOURCE_DIR} ${extern_vector_math_BINARY_DIR} EXCLUDE_FROM_ALL)
    endif()
endif()

campello_renderer_alias(vector_math::vector_math vector_math)
