cmake_minimum_required(VERSION 3.22.1)

project(campello_renderer VERSION 0.53.3)

configure_file(src/campello_renderer_config.h.in campello_renderer_config.h)

set(CMAKE_CXX_STANDARD 20)

# WebAssembly SIMD (-msimd128), on by default: every browser with WebGPU has
# it. Compiles this directory with it (the library and the third-party code it
# builds); the target passes it on to its consumers below.
option(CAMPELLO_RENDERER_WASM_SIMD "WebAssembly builds: use SIMD (-msimd128)" ON)
if(EMSCRIPTEN AND CAMPELLO_RENDERER_WASM_SIMD)
    add_compile_options(-msimd128)
    add_link_options(-msimd128)
endif()

include_directories(inc)

# UWP differs from a desktop Windows build in ways the dependencies don't expect:
# gltf only defines _USE_MATH_DEFINES for the "Windows" platform, and the /sdl
# default turns fopen and deprecation warnings into errors.
if(CMAKE_SYSTEM_NAME STREQUAL "WindowsStore")
    add_compile_definitions(_USE_MATH_DEFINES)
    add_compile_options(/sdl-)
endif()

message(STATUS ${PROJECT_NAME})

# Packaging (see "Install" below and README.md). Dependencies come from an
# installed package of the pinned minor version when there is one (else they
# are fetched and built from source); `cmake --install` writes a package that
# find_package(campello_renderer CONFIG) reads.
option(CAMPELLO_RENDERER_USE_INSTALLED_DEPS "Use installed packages of the pinned dependency versions before fetching them" ON)
option(CAMPELLO_RENDERER_INSTALL "Generate install rules and the find_package package" ${PROJECT_IS_TOP_LEVEL})
include(GNUInstallDirs)

# Public: their types are in campello_renderer's headers.
include(${PROJECT_SOURCE_DIR}/dependencies/vector_math.cmake)
include(${PROJECT_SOURCE_DIR}/dependencies/campello_gpu.cmake)
include(${PROJECT_SOURCE_DIR}/dependencies/gltf.cmake)
set(DEPENDENCIES
    campello_gpu::campello_gpu
    gltf::gltf
    vector_math::vector_math
)

include(${PROJECT_SOURCE_DIR}/dependencies/campello_procedural.cmake)

# Private: used by the implementation only.
include(${PROJECT_SOURCE_DIR}/dependencies/campello_image.cmake)

# Web: static, linked into the app's own .wasm. A SHARED library here is a
# side module the page must fetch and load at runtime (emsdk 7 builds one;
# older releases quietly built a static library).
# Elsewhere shared by default. An app can link every campello library
# statically into its one binary: then set this OFF for each of them, or each
# would carry its own copy.
option(CAMPELLO_RENDERER_SHARED "Build campello_renderer as a shared library (OFF: static)" ON)
if(EMSCRIPTEN OR NOT CAMPELLO_RENDERER_SHARED)
    set(_campello_renderer_library_type STATIC)
else()
    set(_campello_renderer_library_type SHARED)
endif()

add_library(${PROJECT_NAME} ${_campello_renderer_library_type}
    src/campello_renderer.cpp
    src/path_tracer.cpp
    src/realtime_denoiser.cpp
    src/rt_effects.cpp
    src/ddgi.cpp
    src/realtime_effects.cpp
    src/animation.cpp
    src/procedural_texture_baker.cpp
    src/interactivity.cpp
)

# Procedural textures (KHR_texture_procedurals): graphs baked by
# campello_procedural, a static library linked in privately.
target_link_libraries(${PROJECT_NAME} PRIVATE campello_procedural)

# Path tracer denoising (Intel Open Image Denoise, prebuilt): on by default
# where the path tracer runs (macOS).
if(APPLE AND NOT IOS)
    set(_campello_denoiser_default ON)
else()
    set(_campello_denoiser_default OFF)
endif()
option(CAMPELLO_RENDERER_DENOISER "PathTracer::denoise() with Intel Open Image Denoise (downloads its release)" ${_campello_denoiser_default})
if(CAMPELLO_RENDERER_DENOISER)
    include(${PROJECT_SOURCE_DIR}/dependencies/oidn.cmake)
    if(OIDN_FOUND)
        target_link_libraries(${PROJECT_NAME} PRIVATE OpenImageDenoise)
        target_compile_definitions(${PROJECT_NAME} PRIVATE CAMPELLO_RENDERER_DENOISER)
    endif()
endif()

# Enable Unity Build for faster compilation
set_target_properties(${PROJECT_NAME} PROPERTIES UNITY_BUILD ON)

# Windows: none of this library's symbols carry __declspec(dllexport), so
# without this MSVC's linker builds the .dll but never emits the companion
# import .lib, which fails every consumer (test target, example apps) at
# link time with LNK1104 — see CHANGELOG.md's "Windows CI build-only" entry.
if(WIN32)
    set_target_properties(${PROJECT_NAME} PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
endif()

# ---------------------------------------------------------------------------
# Metal shader compilation (Apple platforms only)
# ---------------------------------------------------------------------------
# The compiled shaders are committed (src/shaders/metal_*.h). Rebuilt here
# when default.metal changes, only where this is the top-level project: built
# as a dependency (FetchContent), a fresh checkout's file times could make the
# header look older than its source, and the rebuild (metallib output isn't
# byte-for-byte reproducible) changed the fetched checkout, which then
# couldn't move to a new tag: a consumer's pin bump silently kept the old
# version.
option(CAMPELLO_RENDERER_BUILD_METAL_SHADERS "Rebuild src/shaders/metal_default.h when the Metal shaders change" ${PROJECT_IS_TOP_LEVEL})
if(APPLE AND CAMPELLO_RENDERER_BUILD_METAL_SHADERS)
    set(METAL_SHADER_SOURCE ${CMAKE_CURRENT_SOURCE_DIR}/shaders/metal/default.metal)
    set(METAL_SHADER_HEADER ${CMAKE_CURRENT_SOURCE_DIR}/src/shaders/metal_default.h)
    set(METAL_SHADER_SCRIPT ${CMAKE_CURRENT_SOURCE_DIR}/build_metal_shaders.sh)

    add_custom_command(
        OUTPUT ${METAL_SHADER_HEADER}
        COMMAND ${METAL_SHADER_SCRIPT}
        DEPENDS ${METAL_SHADER_SOURCE}
        COMMENT "Compiling Metal shaders for macOS / iOS..."
        VERBATIM
    )

    add_custom_target(metal_shaders DEPENDS ${METAL_SHADER_HEADER})
    add_dependencies(${PROJECT_NAME} metal_shaders)

    # Ensure CMake tracks the generated header for incremental builds.
    target_sources(${PROJECT_NAME} PRIVATE ${METAL_SHADER_HEADER})
endif()

if(ANDROID)
    set(PLATFORM_LIBS log)
endif()

target_link_libraries(${PROJECT_NAME} PUBLIC
    ${DEPENDENCIES}
    ${PLATFORM_LIBS}
)
target_link_libraries(${PROJECT_NAME} PRIVATE campello_image::campello_image)
add_library(campello_renderer::campello_renderer ALIAS ${PROJECT_NAME})

# On iOS, ensure all shared-library dependencies advertise @rpath install names
# so they can be embedded in an app bundle at @executable_path/Frameworks.
if(IOS)
    foreach(_dep campello_gpu gltf campello_image ${PROJECT_NAME})
        if(TARGET ${_dep})
            set_target_properties(${_dep} PROPERTIES
                INSTALL_NAME_DIR "@rpath"
                BUILD_WITH_INSTALL_NAME_DIR TRUE
            )
        endif()
    endforeach()
endif()

target_include_directories(${PROJECT_NAME} PUBLIC
                           $<BUILD_INTERFACE:${PROJECT_BINARY_DIR}>
                           # Public headers, so consumers don't have to add inc/ by hand
                           # (the include_directories(inc) above is directory-scoped).
                           $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/inc>
                           $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
                           )

# Consumers compile and link with SIMD too (the link tells wasm-opt to accept it).
if(EMSCRIPTEN AND CAMPELLO_RENDERER_WASM_SIMD)
    target_compile_options(${PROJECT_NAME} INTERFACE -msimd128)
    target_link_options(${PROJECT_NAME} INTERFACE -msimd128)
endif()

if(APPLE AND NOT IOS)
    option(CAMPELLO_RENDERER_BUILD_MACOS_EXAMPLE "Build macOS example" OFF)
    if(CAMPELLO_RENDERER_BUILD_MACOS_EXAMPLE)
        add_subdirectory(examples/macos)
    endif()
endif()

if(IOS)
    option(CAMPELLO_RENDERER_BUILD_IOS_EXAMPLE "Build iOS example" OFF)
    if(CAMPELLO_RENDERER_BUILD_IOS_EXAMPLE)
        add_subdirectory(examples/ios)
    endif()
endif()

if(UNIX AND NOT APPLE AND NOT ANDROID)
    option(CAMPELLO_RENDERER_BUILD_LINUX_EXAMPLE "Build Linux example" OFF)
    if(CAMPELLO_RENDERER_BUILD_LINUX_EXAMPLE)
        add_subdirectory(examples/linux)
    endif()
endif()

if(WIN32)
    option(CAMPELLO_RENDERER_BUILD_WINDOWS_EXAMPLE "Build Windows example" OFF)
    if(CAMPELLO_RENDERER_BUILD_WINDOWS_EXAMPLE)
        add_subdirectory(examples/windows)
    endif()
endif()

if(CMAKE_SYSTEM_NAME STREQUAL "WindowsStore")
    option(CAMPELLO_RENDERER_BUILD_UWP_EXAMPLE "Build UWP example (Windows PC and Xbox Developer Mode)" OFF)
    if(CAMPELLO_RENDERER_BUILD_UWP_EXAMPLE)
        add_subdirectory(examples/uwp)
    endif()
endif()

# campello_renderer_add_shader_program(): app shader programs (program.hpp).
include(${CMAKE_CURRENT_SOURCE_DIR}/cmake/CampelloRendererShaders.cmake)

option(CAMPELLO_RENDERER_ECS_SUPPORT "Install ecs.hpp (requires campello_core at compile time)" ON)

option(CAMPELLO_RENDERER_BUILD_TEST "Build unit tests" OFF)
option(CAMPELLO_RENDERER_BUILD_BENCH "Build the frame benchmark (bench/frame_bench.cpp)" OFF)

if(CAMPELLO_RENDERER_BUILD_BENCH)
    add_executable(${PROJECT_NAME}_bench bench/frame_bench.cpp)
    target_link_libraries(${PROJECT_NAME}_bench ${PROJECT_NAME})
endif()

if(CAMPELLO_RENDERER_BUILD_TEST)
    include(CTest)
    include(${PROJECT_SOURCE_DIR}/dependencies/googletest.cmake)

    add_executable(${PROJECT_NAME}_test
        test/main.cpp
        test/interactivity.cpp
        test/image_decoder.cpp
        test/animation.cpp
    )
    set_target_properties(${PROJECT_NAME}_test PROPERTIES UNITY_BUILD ON)
    target_link_libraries(${PROJECT_NAME}_test
        ${PROJECT_NAME}
        campello_image::campello_image  # test/image_decoder.cpp; linked privately by the library
        gtest
    )
    # The embedded Metal shaders' target systems (EmbeddedMetalShaders tests).
    target_compile_definitions(${PROJECT_NAME}_test PRIVATE CAMPELLO_RENDERER_SHADER_HEADERS="${CMAKE_CURRENT_SOURCE_DIR}/src/shaders")
    # ecs.hpp's tests need campello_core (header-only), which isn't fetched:
    # -DCAMPELLO_RENDERER_TEST_CORE_DIR=<campello_core checkout> adds them.
    set(CAMPELLO_RENDERER_TEST_CORE_DIR "" CACHE PATH "campello_core checkout for the ecs.hpp tests (empty: not built)")
    if(CAMPELLO_RENDERER_TEST_CORE_DIR)
        target_sources(${PROJECT_NAME}_test PRIVATE test/ecs.cpp)
        target_include_directories(${PROJECT_NAME}_test PRIVATE ${CAMPELLO_RENDERER_TEST_CORE_DIR}/include)
    endif()
    # App shader program used by the program tests (registerProgram()).
    campello_renderer_add_shader_program(
        TARGET ${PROJECT_NAME}_test
        NAME element_id
        SLANG test/shaders/element_id.slang
        METAL test/shaders/element_id.metal
        WGSL test/shaders/element_id.wgsl
        VULKAN_VERTEX test/shaders/element_id.vert
        VULKAN_FRAGMENT test/shaders/element_id.frag
        DIRECTX test/shaders/element_id.hlsl
        VERTEX_READS "semanticBit(VertexSemantic::position) | semanticBit(VertexSemantic::custom0)")
    # App program using the lighting inputs and its own G-buffer stages (Metal).
    campello_renderer_add_shader_program(
        TARGET ${PROJECT_NAME}_test
        NAME custom_lit
        METAL test/shaders/custom_lit.metal
        VERTEX_READS "semanticBit(VertexSemantic::position)")
    # App program for a loaded asset: deforms, tinted by its parameters.
    campello_renderer_add_shader_program(
        TARGET ${PROJECT_NAME}_test
        NAME tint_deform
        METAL test/shaders/tint_deform.metal
        VULKAN_VERTEX test/shaders/tint_deform.vert
        VULKAN_FRAGMENT test/shaders/tint_deform.frag
        WGSL test/shaders/tint_deform.wgsl
        DIRECTX test/shaders/tint_deform.hlsl
        VERTEX_READS "semanticBit(VertexSemantic::position) | semanticBit(VertexSemantic::normal) | semanticBit(VertexSemantic::joints) | semanticBit(VertexSemantic::weights)")
    if(EMSCRIPTEN)
        # WebGPU: the suite is a web page, run in headless Chrome by
        # campello_gpu's tests/webgpu/run_in_browser.mjs (see test/webgpu/).
        set_target_properties(${PROJECT_NAME}_test PROPERTIES SUFFIX ".html")
        target_link_options(${PROJECT_NAME}_test PRIVATE
            -sALLOW_MEMORY_GROWTH=1
            -sSTACK_SIZE=4MB
            -sASYNCIFY_STACK_SIZE=262144
            --shell-file ${CMAKE_CURRENT_SOURCE_DIR}/test/webgpu/shell.html)
        set_property(TARGET ${PROJECT_NAME}_test APPEND PROPERTY LINK_DEPENDS
            ${CMAKE_CURRENT_SOURCE_DIR}/test/webgpu/shell.html)
    else()
        add_test(NAME ${PROJECT_NAME}_test COMMAND ${PROJECT_NAME}_test)
    endif()

    # Windows: cmake --build only updates DLLs inside their own target output
    # directories (_deps/extern_campello_gpu-build/<config>/, etc.) — nothing
    # puts a fresh copy next to campello_renderer_test.exe itself, so running
    # (or ctest-ing) it fails with STATUS_DLL_NOT_FOUND. Mirrors the identical
    # POST_BUILD copy step in examples/windows/CMakeLists.txt.
    if(WIN32)
        foreach(dep_target ${PROJECT_NAME} campello_gpu gltf campello_image)
            if(TARGET ${dep_target})
                add_custom_command(TARGET ${PROJECT_NAME}_test POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:${dep_target}>
                        $<TARGET_FILE_DIR:${PROJECT_NAME}_test>
                    COMMENT "Copying ${dep_target} DLL next to ${PROJECT_NAME}_test.exe"
                )
            endif()
        endforeach()
    endif()
endif()

# ---------------------------------------------------------------------------
# Install: `cmake --install <build>` writes the library, headers, the shader
# program helpers and lib/cmake/campello_renderer, so that
#
#   find_package(campello_renderer 0.49 CONFIG REQUIRED)
#   target_link_libraries(app PRIVATE campello_renderer::campello_renderer)
#
# links the prebuilt library instead of compiling it. campello_gpu, gltf and
# vector_math (public dependencies) and campello_image (a shared library it
# loads) are installed with it when this build fetched them, and Open Image
# Denoise's libraries when the denoiser is on. campello_procedural is linked
# in. Shared builds only (not the web, whose static library would also have
# to export its private dependencies).
# ---------------------------------------------------------------------------
get_target_property(_cr_library_type ${PROJECT_NAME} TYPE)
if(CAMPELLO_RENDERER_INSTALL AND NOT _cr_library_type STREQUAL "SHARED_LIBRARY")
    message(STATUS "campello_renderer: ${_cr_library_type} on this platform, no install rules")
elseif(CAMPELLO_RENDERER_INSTALL)
    include(CMakePackageConfigHelpers)
    set(_cr_cmake_dir ${CMAKE_INSTALL_LIBDIR}/cmake/campello_renderer)

    # Installed, the library finds its dependencies next to it.
    if(APPLE)
        set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "@loader_path")
    elseif(UNIX)
        set_target_properties(${PROJECT_NAME} PROPERTIES INSTALL_RPATH "$ORIGIN")
    endif()

    install(TARGETS ${PROJECT_NAME}
        EXPORT campello_rendererTargets
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    # ecs.hpp and culling.hpp need campello_core (header-only) at compile time.
    if(CAMPELLO_RENDERER_ECS_SUPPORT)
        install(DIRECTORY inc/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    else()
        install(DIRECTORY inc/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
            PATTERN "ecs.hpp" EXCLUDE PATTERN "culling.hpp" EXCLUDE)
    endif()
    install(FILES ${PROJECT_BINARY_DIR}/campello_renderer_config.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT campello_rendererTargets
        FILE        campello_rendererTargets.cmake
        NAMESPACE   campello_renderer::
        DESTINATION ${_cr_cmake_dir})
    install(FILES
        cmake/CampelloRendererShaders.cmake
        cmake/campello_embed_shaders.cmake
        DESTINATION ${_cr_cmake_dir})
    if(CAMPELLO_RENDERER_DENOISER AND OIDN_FOUND)
        install(DIRECTORY ${CAMPELLO_RENDERER_DENOISER_LIBRARY_DIR}/
            DESTINATION ${CMAKE_INSTALL_LIBDIR}
            FILES_MATCHING PATTERN "*.dylib" PATTERN "*.so*" PATTERN "*.dll"
            PATTERN "cmake" EXCLUDE)
    endif()

    # Upper bounds of the dependency versions the package accepts (next minor).
    foreach(_cr_dep GPU GLTF VECTOR_MATH)
        string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _cr_match "${CAMPELLO_RENDERER_${_cr_dep}_VERSION}")
        math(EXPR _cr_minor "${CMAKE_MATCH_2} + 1")
        set(_cr_${_cr_dep}_NEXT ${CMAKE_MATCH_1}.${_cr_minor})
    endforeach()
    configure_package_config_file(cmake/campello_rendererConfig.cmake.in
        ${PROJECT_BINARY_DIR}/campello_rendererConfig.cmake
        INSTALL_DESTINATION ${_cr_cmake_dir}
        PATH_VARS CMAKE_INSTALL_INCLUDEDIR)
    # 0.x: a minor release may break the API, so only the same minor matches.
    write_basic_package_version_file(
        ${PROJECT_BINARY_DIR}/campello_rendererConfigVersion.cmake
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMinorVersion)
    install(FILES
        ${PROJECT_BINARY_DIR}/campello_rendererConfig.cmake
        ${PROJECT_BINARY_DIR}/campello_rendererConfigVersion.cmake
        DESTINATION ${_cr_cmake_dir})
endif()
