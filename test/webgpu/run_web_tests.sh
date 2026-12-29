#!/bin/bash
# Builds campello_renderer's test suite with Emscripten and runs it in
# headless Chrome (WebGPU), using campello_gpu's tests/webgpu/run_in_browser.mjs.
#
#   source ~/emsdk/emsdk_env.sh            # Emscripten 4.0.10+ (emdawnwebgpu)
#   test/webgpu/run_web_tests.sh [build-dir]
#
# Environment: CAMPELLO_GPU_DIR (campello_gpu checkout, default ../campello_gpu,
# also used as the campello_gpu source; else the one CMake fetches), CHROME_PATH /
# CHROME_FLAGS (runner), CAMPELLO_WEB_TEST_FILTER (a gtest filter, default all),
# CAMPELLO_WEB_TEST_TIMEOUT (seconds, default 300).
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
repo="$(cd "$here/../.." && pwd)"
gpu="${CAMPELLO_GPU_DIR:-$repo/../campello_gpu}"
build="${1:-$repo/build/web}"
command -v emcmake > /dev/null || { echo "run_web_tests: emcmake not found (source emsdk_env.sh)" >&2; exit 3; }
local_gpu=()
if [ -f "$gpu/tests/webgpu/run_in_browser.mjs" ]; then
    local_gpu=(-DFETCHCONTENT_SOURCE_DIR_EXTERN_CAMPELLO_GPU="$gpu")
else
    gpu="$build/_deps/extern_campello_gpu-src"
fi
emcmake cmake -S "$repo" -B "$build" -DCMAKE_BUILD_TYPE=Release -DCAMPELLO_RENDERER_BUILD_TEST=ON \
    ${local_gpu[@]+"${local_gpu[@]}"} ${CAMPELLO_WEB_CMAKE_ARGS:-}
cmake --build "$build" --target campello_renderer_test -j8
page="$build/campello_renderer_test.html"
if [ -n "${CAMPELLO_WEB_TEST_FILTER:-}" ]; then
    grep -q -- '--gtest_filter=\*' "$page" || { echo "run_web_tests: no filter to replace in $page" >&2; exit 3; }
    sed "s|--gtest_filter=\*|--gtest_filter=$CAMPELLO_WEB_TEST_FILTER|" "$page" > "$build/campello_renderer_test_filtered.html"
    page="$build/campello_renderer_test_filtered.html"
fi
node "$gpu/tests/webgpu/run_in_browser.mjs" "$page" --timeout="${CAMPELLO_WEB_TEST_TIMEOUT:-300}"
