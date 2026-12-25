# campello_renderer

A native, cross-platform 3D renderer for glTF 2.0 scenes, built on top of [campello_gpu](https://github.com/rusoleal/campello_gpu) (Vulkan/Metal/DirectX 12 abstraction) and [gltf](https://github.com/rusoleal/gltf) (C++ glTF/GLB loader). C++20, ships as a shared library.

It implements a full metallic-roughness PBR pipeline with image-based lighting, matching the [Khronos glTF-Sample-Viewer](https://github.com/KhronosGroup/glTF-Sample-Viewer) reference as closely as practical, across Metal, Vulkan, and DirectX 12 from a single shared C++ core.

[![Build](https://github.com/rusoleal/campello_renderer/actions/workflows/build.yml/badge.svg)](https://github.com/rusoleal/campello_renderer/actions/workflows/build.yml)
[![Release](https://github.com/rusoleal/campello_renderer/actions/workflows/release.yml/badge.svg)](https://github.com/rusoleal/campello_renderer/actions/workflows/release.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

## 🚀 Part of the Campello Engine

This project is a module within the **Campello** ecosystem.

👉 Main repository: https://github.com/rusoleal/campello

Campello is a modular, composable game engine built as a collection of independent libraries.
Each module is designed to work standalone, but integrates seamlessly into the engine runtime.

## Features

- **Metallic-roughness PBR** — Cook-Torrance GGX BRDF, normal mapping, punctual lights (`KHR_lights_punctual`)
- **Image-based lighting** — GGX-prefiltered specular + Lambertian diffuse irradiance cubemaps and a BRDF LUT, baked in-engine from any equirectangular or cubemap environment
- **glTF extensions** — `KHR_materials_iridescence`, `KHR_materials_emissive_strength`, `KHR_materials_transmission` (screen-space refraction), `KHR_materials_clearcoat`/`sheen`/`specular`/`anisotropy`, `KHR_texture_basisu` (GPU-compressed textures), `KHR_texture_procedurals` (CPU/GPU procedural texture baking), `EXT_mesh_gpu_instancing`, sparse accessors
- **Animation & deformation** — skeletal animation, joint skinning, morph targets (POSITION/NORMAL blending, up to 8 targets per primitive)
- **Post-processing** — FXAA and SSAA anti-aliasing
- **Offscreen rendering** — render to an arbitrary texture and read pixels back, no window/swapchain required
- **Optional ECS bridge** (`ecs.hpp`) — drives the renderer from a [campello_core](https://github.com/rusoleal/campello_core) ECS world (`Transform`/`Camera`/`MeshRenderer`/light components) instead of a loaded glTF scene graph
- **Three GPU backends from one shared core** — Metal (macOS/iOS), Vulkan (Android/Linux), DirectX 12 (Windows)

## Supported Platforms

| Platform | Status | GPU Backend | Artifacts |
|----------|--------|--------------|-----------|
| macOS | ✅ | Metal | `.dylib` library + example app |
| iOS | ✅ | Metal | `.a` static library |
| Android | ✅ | Vulkan | `.so` library + APK |
| Windows | ✅ | DirectX 12 | `.dll` library + example app |
| Linux | ⚠️ (build only) | Vulkan | `.so` library — Vulkan backend incomplete, tests disabled in CI |

## Quick Start

```cpp
#include <campello_renderer/campello_renderer.hpp>
#include <gltf/gltf.hpp>

using namespace systems::leal::campello_renderer;
using namespace systems::leal::gltf;

// `device` is a campello_gpu::Device your platform's windowing code created
// (a Metal/Vulkan/DirectX 12 device wired to your window's surface).
auto renderer = std::make_shared<Renderer>(device);

renderer->createDefaultPipelines(colorFormat); // compile built-in shader pipelines, once
renderer->resize(width, height);               // create the depth buffer; call again on resize

auto asset = GLTF::loadGLB(fileBytes, fileSize);
renderer->setAsset(asset);                     // upload GPU buffers/textures for the scene

// Each frame:
renderer->update(deltaTimeSeconds);            // advance animations (real elapsed time, not a fixed step)
renderer->render(colorView);                   // render to your swapchain/offscreen target
// — or renderer->render() to target the device's own swapchain directly (Android and similar).
```

See `inc/campello_renderer/campello_renderer.hpp` for the full public API, and `examples/` for complete, platform-specific applications (drag-and-drop glTF/HDR loading, orbit camera, animation playback).

## Dependencies

* [systems::leal::gltf](https://github.com/rusoleal/gltf) v0.13.1 — C++ glTF/GLB asset loader
* [systems::leal::campello_gpu](https://github.com/rusoleal/campello_gpu) v0.48.1 — Low-level multiplatform GPU abstraction (Vulkan, Metal, DirectX 12)
* [systems::leal::campello_image](https://github.com/rusoleal/campello_image) v0.13.0 — Image decoding (PNG, JPEG, WebP, HDR, OpenEXR) + GPU-compressed texture transcoding (Basis Universal / KTX2); linked privately
* [systems::leal::vector_math](https://github.com/rusoleal/vector_math) v0.7.0 — Vector/matrix/quaternion math, SIMD-accelerated
* [campello_procedural](https://github.com/rusoleal/campello_procedural) v0.4.0 — procedural texture graphs; static, linked privately

Each comes from, in order: a target the parent project already defines, an
installed package of the pinned minor version (`CAMPELLO_RENDERER_USE_INSTALLED_DEPS`,
on; `CMAKE_DISABLE_FIND_PACKAGE_<Package>=ON` skips one), or CMake
`FetchContent` at the pinned tag (`dependencies/*.cmake`): no manual setup required.

### Consume prebuilt (find_package)

Build and install once, then only link it:

```bash
cmake -S campello_renderer -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
cmake --install build --prefix ~/campello   # also campello_gpu, gltf, vector_math, campello_image (and OIDN on macOS)
```

```cmake
# configure with -DCMAKE_PREFIX_PATH=~/campello
find_package(campello_renderer 0.49 CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE campello_renderer::campello_renderer)
# campello_renderer_add_shader_program() is defined too.
```

The package matches the same minor version only (0.x). Shared builds only
(not the web). `CAMPELLO_RENDERER_INSTALL` (on when top level) turns the
install rules off. `campello_renderer::campello_renderer` also names the
target in source builds.

### Release packages for iOS and Android

The iOS and Android packages on the [releases page](https://github.com/rusoleal/campello_renderer/releases) have both kinds of library: `shared/` and `static/` (Android: one of each per ABI, `<abi>/shared` and `<abi>/static`), with campello_gpu, gltf, campello_image and vector_math. Pick one with `CMAKE_PREFIX_PATH`; the code above is the same for both.

```bash
# iOS (arm64 devices, iOS 14 or later)
-DCMAKE_PREFIX_PATH=<package>/shared -DCMAKE_FIND_ROOT_PATH=<package>/shared   # or static
# Android (API 30 or later), with -DANDROID_STL=c++_shared for shared/
-DCMAKE_PREFIX_PATH=<package>/$ABI/static -DCMAKE_FIND_ROOT_PATH=<package>/$ABI/static
```

- **Shared**: put the libraries in the app (iOS: embed and sign them; Android: package them, and `libc++_shared.so`).
- **Static**: one binary, nothing else to ship. Link every campello library statically, or the app would carry two copies.

`./package_mobile.sh ios` and `ANDROID_NDK=<ndk> ./package_mobile.sh android <abi>` build the same folders in `package/`.

## Building

The library is consumed as a CMake dependency. Minimum CMake version: 3.22.1.

### Android (primary runtime target)

```bash
cd examples/android
./gradlew assembleDebug   # debug APK
./gradlew build           # debug + release
```

### macOS

```bash
# Library + unit tests
cmake -S . -B build/macos/debug -DCAMPELLO_RENDERER_BUILD_TEST=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/macos/debug
ctest --test-dir build/macos/debug

# Example app (Debug or Release), with or without Metal API Validation
./build_macos_example.sh Debug
./run_macos_example_debug.sh
```

### Windows

```powershell
cmake -S . -B build/windows/debug -DCAMPELLO_RENDERER_BUILD_TEST=ON -DCAMPELLO_RENDERER_BUILD_WINDOWS_EXAMPLE=ON -DCMAKE_BUILD_TYPE=Debug
cmake --build build/windows/debug --config Debug
.\build\windows\debug\Debug\campello_renderer_test.exe
```

### Linux

```bash
./build_linux_example.sh
./run_linux_example_debug.sh
```

### iOS

```bash
./build_ios_example.sh
```

## Changelog

See [CHANGELOG.md](CHANGELOG.md).
