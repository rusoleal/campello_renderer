// FXAA for WebGPU (Renderer::setFxaaEnabled()): as shaders/vulkan/fxaa.frag,
// after FXAA 3.11 by Timothy Lottes, simplified. Its own group 0 (the scene,
// its sampler, one over the scene's size).

struct FxaaUniforms {
    rcpFrame: vec2f,
    pad: vec2f,
}

@group(0) @binding(0) var fxaaSource: texture_2d<f32>;
@group(0) @binding(1) var fxaaSampler: sampler;
@group(0) @binding(2) var<uniform> fxaa: FxaaUniforms;

struct FxaaOut {
    @builtin(position) position: vec4f,
    @location(0) uv: vec2f,  // of the target, (0, 0) = top-left
}

@vertex
fn vs_fxaa(@builtin(vertex_index) index: u32) -> FxaaOut {
    var pos = vec2f(-1.0, -1.0);
    if (index == 1u) { pos = vec2f(3.0, -1.0); }
    if (index == 2u) { pos = vec2f(-1.0, 3.0); }
    var o: FxaaOut;
    o.position = vec4f(pos, 0.0, 1.0);
    o.uv = vec2f((pos.x + 1.0) * 0.5, (1.0 - pos.y) * 0.5);
    return o;
}

fn fxaaColor(uv: vec2f) -> vec3f { return textureSampleLevel(fxaaSource, fxaaSampler, uv, 0.0).rgb; }
fn fxaaLuma(rgb: vec3f) -> f32 { return dot(rgb, vec3f(0.299, 0.587, 0.114)); }

@fragment
fn fs_fxaa(v: FxaaOut) -> @location(0) vec4f {
    let uv = v.uv;
    let rcp = fxaa.rcpFrame;
    let rgbM = fxaaColor(uv);
    let lumaNW = fxaaLuma(fxaaColor(uv + vec2f(-1.0, -1.0) * rcp));
    let lumaNE = fxaaLuma(fxaaColor(uv + vec2f(1.0, -1.0) * rcp));
    let lumaSW = fxaaLuma(fxaaColor(uv + vec2f(-1.0, 1.0) * rcp));
    let lumaSE = fxaaLuma(fxaaColor(uv + vec2f(1.0, 1.0) * rcp));
    let lumaM = fxaaLuma(rgbM);
    let lumaMin = min(lumaM, min(min(lumaNW, lumaNE), min(lumaSW, lumaSE)));
    let lumaMax = max(lumaM, max(max(lumaNW, lumaNE), max(lumaSW, lumaSE)));
    if (lumaMax - lumaMin < max(0.0833, lumaMax * 0.166)) { return vec4f(rgbM, 1.0); }

    var dir = vec2f(-((lumaNW + lumaNE) - (lumaSW + lumaSE)), (lumaNW + lumaSW) - (lumaNE + lumaSE));
    let dirReduce = max((lumaNW + lumaNE + lumaSW + lumaSE) * 0.25 * 0.125, 1.0 / 128.0);
    let rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
    dir = clamp(dir * rcpDirMin, vec2f(-8.0), vec2f(8.0)) * rcp;

    let rgbA = 0.5 * (fxaaColor(uv + dir * (1.0 / 3.0 - 0.5)) + fxaaColor(uv + dir * (2.0 / 3.0 - 0.5)));
    let rgbB = rgbA * 0.5 + 0.25 * (fxaaColor(uv - dir * 0.5) + fxaaColor(uv + dir * 0.5));
    let lumaB = fxaaLuma(rgbB);
    if (lumaB < lumaMin || lumaB > lumaMax) { return vec4f(rgbA, 1.0); }
    return vec4f(rgbB, 1.0);
}
