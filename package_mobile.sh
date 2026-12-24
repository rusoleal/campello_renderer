#!/bin/bash
# The iOS and Android release packages, for apps that link campello_renderer
# dynamically or statically. Used by .github/workflows/release.yml.
#
#   ./package_mobile.sh ios
#   ANDROID_NDK=<ndk> ./package_mobile.sh android arm64-v8a
#
# Writes package/campello_renderer-ios/ or package/campello_renderer-android/<abi>/:
#   shared/  the shared libraries (campello_renderer, campello_gpu, gltf, campello_image)
#   static/  the same as static libraries, with those they need
# Each with include/, lib/ and find_package(campello_renderer CONFIG)
# (CMAKE_PREFIX_PATH: the folder). Both are then linked by test/package, with
# every symbol resolved: a package missing a library fails.

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PLATFORM="${1:?usage: $0 ios | android <abi>}"
JOBS="${JOBS:-$(getconf _NPROCESSORS_ONLN)}"

case "$PLATFORM" in
    ios)
        NAME=ios
        OUT="$ROOT/package/campello_renderer-ios"
        CONFIGURE=(-DCMAKE_SYSTEM_NAME=iOS -DCMAKE_OSX_DEPLOYMENT_TARGET=14.0 -DCMAKE_OSX_ARCHITECTURES=arm64
                   -DCMAKE_XCODE_ATTRIBUTE_CODE_SIGNING_ALLOWED=NO)
        SHARED=dylib
        # System libraries the static libraries use.
        SYSTEM='"-framework Metal" "-framework Foundation" "-framework QuartzCore" "-framework CoreVideo" objc'
        strip_static() { :; }  # Release builds have no debug information
        ;;
    android)
        ABI="${2:?usage: $0 android <abi>}"
        : "${ANDROID_NDK:?set ANDROID_NDK to the NDK folder}"
        NAME="android-$ABI"
        OUT="$ROOT/package/campello_renderer-android/$ABI"
        # c++_shared: several shared libraries in one app must share one C++
        # runtime. The app brings libc++_shared.so (Gradle does it).
        CONFIGURE=("-DCMAKE_TOOLCHAIN_FILE=$ANDROID_NDK/build/cmake/android.toolchain.cmake" "-DANDROID_ABI=$ABI"
                   -DANDROID_PLATFORM=android-30 -DANDROID_STL=c++_shared
                   -DANDROID_SUPPORT_FLEXIBLE_PAGE_SIZES=ON)  # 16 KB pages, which Google Play asks for
        SHARED=so
        SYSTEM='log android nativewindow vulkan'
        # The NDK's toolchain compiles with -g in Release too.
        strip_static() { "$ANDROID_NDK"/toolchains/llvm/prebuilt/*/bin/llvm-strip --strip-debug "$@"; }
        ;;
    *) echo "unknown platform: $PLATFORM" >&2; exit 2 ;;
esac

BUILD="$ROOT/build/package/$NAME"
rm -rf "$OUT"

build() {  # <shared|static> <options>
    local mode=$1; shift
    cmake -S "$ROOT" -B "$BUILD-$mode" -DCMAKE_BUILD_TYPE=Release "${CONFIGURE[@]}" "$@"
    cmake --build "$BUILD-$mode" --parallel "$JOBS"
}

# --- Shared: the project's own install rules. ---
build shared -DCAMPELLO_RENDERER_INSTALL=ON
cmake --install "$BUILD-shared" --prefix "$OUT/shared" --strip

# --- Static: no install rules (the libraries it needs have none), so the
# archives are collected here, with a find_package configuration for them. ---
build static -DCAMPELLO_RENDERER_SHARED=OFF -DCAMPELLO_GPU_SHARED=OFF -DCAMPELLO_IMAGE_SHARED=OFF -DGLTF_SHARED=OFF
CMAKE_DIR="$OUT/static/lib/cmake/campello_renderer"
mkdir -p "$CMAKE_DIR"
cp -R "$OUT/shared/include" "$OUT/static/include"
cp "$OUT/shared/lib/cmake/campello_renderer/"{campello_rendererConfigVersion,CampelloRendererShaders,campello_embed_shaders}.cmake "$CMAKE_DIR/"
# In link order: each before those it uses. (basisu_encoder also has the Zstd
# campello_image compresses with.)
LIBRARIES=(campello_renderer campello_procedural campello_image basisu_encoder gltf draco webpdecoder cpufeatures-webp
           meshoptimizer campello_gpu vector_math)
PACKED=()
for library in "${LIBRARIES[@]}"; do
    file="$(find "$BUILD-static" -name "lib$library.a" | head -1)"
    if [ -z "$file" ]; then
        [ "$library" = cpufeatures-webp ] && continue  # Android on ARM only
        echo "lib$library.a wasn't built" >&2
        exit 1
    fi
    cp "$file" "$OUT/static/lib/"
    PACKED+=("$library")
done
strip_static "$OUT/static/lib/"*.a
sed -e "s|@LIBRARIES@|${PACKED[*]}|" -e "s|@SYSTEM@|$SYSTEM|" \
    "$ROOT/cmake/campello_rendererStaticConfig.cmake.in" > "$CMAKE_DIR/campello_rendererConfig.cmake"

# --- Check: an app's library links against each. ---
for mode in shared static; do
    rm -rf "$BUILD-test-$mode"
    # The find root: cross-compiling, packages are only looked for there.
    cmake -S "$ROOT/test/package" -B "$BUILD-test-$mode" -DCMAKE_BUILD_TYPE=Release "${CONFIGURE[@]}" \
        "-DCMAKE_PREFIX_PATH=$OUT/$mode" "-DCMAKE_FIND_ROOT_PATH=$OUT/$mode"
    cmake --build "$BUILD-test-$mode" --parallel "$JOBS"
    test -f "$BUILD-test-$mode/libpackage_test.$SHARED"
done
echo "== $OUT"
(cd "$OUT" && find . -path '*/lib/*' -type f | sort)
