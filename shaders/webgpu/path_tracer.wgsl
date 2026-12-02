// Path tracer, WebGPU (PathTracer, path_tracer.hpp): the port of
// shaders/metal/path_tracer.metal to campello_gpu's software ray tracing
// (inline ray queries in compute shaders: campello_traceRay). The same
// image: keep the two in step (lighting, sampling, random numbers).
//
// What differs from Metal, for WebGPU's limits (8 storage buffers and 16
// sampled textures per stage) and campello_gpu's (no storage textures):
//   - Each triangle's data in one buffer (`tri`, TRI_STRIDE vec4s): its face
//     normal, its corners' texture coordinates (2), normals (3), tangent.
//   - The instances, materials, the sky's sampling table, the light portals,
//     the emissive triangles and their distribution in one read-only buffer
//     (`sceneData`, vec4s), at offsets given in u.webOffsets / webOffsets2.
//   - The second moments in `aux`, after the two guides.
//   - The tone-mapped image into a buffer (`outWords`, rgba8 rows padded to
//     256 bytes, from word OUT_FIRST_WORD; word 0 counts the converged
//     pixels), which PathTracer copies into its output texture.
//   - Material textures bound one by one (texture0..), as many as the
//     device allows (PathTracer::MAX_WEB_TEXTURES); WGSL has no texture
//     arrays of different sizes, so sampleTexture() switches over them.
//   - Inline queries have no candidate hits: alpha-masked surfaces are
//     tested after the closest hit, which is retraced past it when it fails.
//   - Perspective and panorama images only (no reflections, indirect light
//     or probe rays from a G-buffer: PathTracer refuses those here).
//
// Entry points: faceNormals, emissiveTriangles, environmentLuminance (each
// with its own bindings, below) and pathTrace.

const PI: f32 = 3.14159265358979323846;
const ALMOST_ONE: f32 = 0.99999994;  // the float below 1 (0x1.fffffep-1)
const TRI_STRIDE: u32 = 7u;          // vec4s per triangle in `tri`

// ---------------------------------------------------------------------------
// Face normals (faceNormals): bindings of their own, group 0
// ---------------------------------------------------------------------------
struct NormalParams {
    triangleCount: u32,
    outOffset: u32,     // first triangle's index in `tri`
    indexFormat: u32,   // 0 none (triangle soup), 1 uint16, 2 uint32
    vertexStride: u32,  // bytes between positions
    uvFormat: u32,      // 0 none, 1 float2, 2 unorm16x2, 3 unorm8x2
    uvStride: u32,      // bytes between texture coordinates
    normalFormat: u32,  // 0 none (face normals), 1 float3
    normalStride: u32,  // bytes between normals
}

// ---------------------------------------------------------------------------
// Path tracing
// ---------------------------------------------------------------------------
struct TraceUniforms {
    invViewProj: mat4x4f,     // clip -> world
    cameraPos: vec4f,         // xyz: the eye
    sunDirection: array<vec4f, 4>,  // xyz towards the light (unit), w = cos of its angular radius
    sunRadiance: array<vec4f, 4>,   // rgb irradiance; w = 1 for a light in use
    params: vec4f,            // x environment intensity, y exposure (EV), z max bounces, w first sample number
    size: vec4u,              // width, height, sky visible (1) or clear colour, mode (0 perspective, 1 panorama)
    clearColor: vec4f,
    cameraForward: vec4f,
    cameraRight: vec4f,
    cameraUp: vec4f,
    tuning: vec4f,            // x indirect clamp, y sampler (0 random, 1 Sobol), z noise target, w its minimum samples
    envSampling: vec4u,       // x environment table resolution, y portals, z resolution divisor, w samples in this dispatch
    lights: vec4u,            // x emissive triangles, y first row of this dispatch
    camera: vec4f,            // x aperture radius, y focus distance, z tone mapping
    probeOrigin: vec4f,       // (probe rays: Metal only)
    probeSpacing: vec4f,
    probeCount: vec4u,
    probeRotation: mat4x4f,
    webOffsets: vec4u,        // in `sceneData` (vec4s): x materials, y the sky's table, z portals, w emissive triangles
    webOffsets2: vec4u,       // x the emitters' distribution (vec4s); y 1 when some materials are alpha-masked; zw the output's size
}

struct InstanceInfo {
    normalMatrix0: vec4f,
    normalMatrix1: vec4f,
    normalMatrix2: vec4f,
    normalOffset: u32,  // first triangle in `tri`
    material: u32,
    lightOffset: u32,   // its triangles' first entry in the emissive light list + 1 (0: none)
    pad1: u32,
    model0: vec4f,
    model1: vec4f,
    model2: vec4f,
}

struct MaterialInfo {
    baseColor: vec4f,
    emissive: vec4f,
    roughness: f32,
    metallic: f32,
    transmission: f32,
    ior: f32,
    unlit: f32,
    worldMapping: f32,
    worldMappingUp: f32,
    texture: i32,
    uvRow0: vec4f,
    uvRow1: vec4f,
    average: vec4f,
    normalTexture: i32,
    mrTexture: i32,
    normalScale: f32,
    doubleSided: f32,
    normalUvRow0: vec4f,
    normalUvRow1: vec4f,
    alphaCutoff: f32,
    macroVariation: f32,  // the world mapping's macro variation (default.wgsl), 0: off
    pad1: f32,
    pad2: f32,
}

const OUT_FIRST_WORD: u32 = 64u;  // the image's first word in outWords (256 bytes: copies start aligned)

@group(0) @binding(0) var scene: campello_acceleration_structure;
@group(0) @binding(1) var<storage, read_write> accum: array<vec4f>;
@group(0) @binding(2) var<uniform> u: TraceUniforms;
@group(0) @binding(3) var<storage, read> sceneData: array<vec4f>;
@group(0) @binding(4) var<storage, read> tri: array<vec4f>;
@group(0) @binding(5) var<storage, read_write> aux: array<vec4f>;  // albedo [0, P), normal [P, 2P), moments [2P, 3P) in x
@group(0) @binding(6) var<storage, read_write> outWords: array<atomic<u32>>;
@group(0) @binding(7) var environment: texture_cube<f32>;
@group(0) @binding(8) var envSampler: sampler;
@group(0) @binding(9) var texSampler: sampler;
//@TEXTURE_BINDINGS@

// The instances (INSTANCE_VEC4S each from 0) and materials (MATERIAL_VEC4S
// each from u.webOffsets.x) in sceneData, as PathTracer's InstanceInfo and
// MaterialInfo lay them out.
const INSTANCE_VEC4S: u32 = 7u;
const MATERIAL_VEC4S: u32 = 11u;

fn instanceAt(i: u32) -> InstanceInfo {
    let b = i * INSTANCE_VEC4S;
    let w = bitcast<vec4u>(sceneData[b + 3u]);
    return InstanceInfo(sceneData[b], sceneData[b + 1u], sceneData[b + 2u], w.x, w.y, w.z, w.w,
                        sceneData[b + 4u], sceneData[b + 5u], sceneData[b + 6u]);
}

fn materialAt(i: u32) -> MaterialInfo {
    let b = u.webOffsets.x + i * MATERIAL_VEC4S;
    let a = sceneData[b + 2u];
    let c = sceneData[b + 3u];
    let d = sceneData[b + 7u];
    return MaterialInfo(sceneData[b], sceneData[b + 1u], a.x, a.y, a.z, a.w, c.x, c.y, c.z, bitcast<i32>(c.w),
                        sceneData[b + 4u], sceneData[b + 5u], sceneData[b + 6u], bitcast<i32>(d.x), bitcast<i32>(d.y),
                        d.z, d.w, sceneData[b + 8u], sceneData[b + 9u], sceneData[b + 10u].x, sceneData[b + 10u].y, 0.0, 0.0);
}

// A (cdf, pdf) pair of a table stored two per vec4 from vec4 `base`.
fn tablePair(base: u32, i: u32) -> vec2f {
    let v = sceneData[base + (i >> 1u)];
    return select(v.xy, v.zw, (i & 1u) == 1u);
}

// Material texture `index` at uv (level 0), white where there's none.
fn sampleTexture(index: i32, uv: vec2f) -> vec4f {
    switch (index) {
//@TEXTURE_CASES@
        default: { return vec4f(1.0); }
    }
}

// Macro variation (Renderer::setMaterialMacroVariation()): a world-mapped
// texture breaks up its tiling over a few repeats. A second sample, rotated
// and scaled, shows through in large patches, and brightness and warmth
// drift, by the material's strength (0..1). The same integer hash in every
// backend and in the path tracers, so traced and drawn images agree.
fn macroHash(c: vec2f) -> f32 {
    let i = vec2i(c);
    var h = (bitcast<u32>(i.x) * 0x8da6b343u) ^ (bitcast<u32>(i.y) * 0xd8163841u);
    h ^= h >> 15u; h *= 0x2c1b3c6du; h ^= h >> 12u; h *= 0x297a2d39u; h ^= h >> 15u;
    return f32(h) * (1.0 / 4294967296.0);
}
fn macroNoise(p: vec2f) -> f32 {
    let i = floor(p);
    let f = p - i;
    let u = f * f * (3.0 - 2.0 * f);
    return mix(mix(macroHash(i), macroHash(i + vec2f(1.0, 0.0)), u.x),
               mix(macroHash(i + vec2f(0.0, 1.0)), macroHash(i + vec2f(1.0, 1.0)), u.x), u.y);
}
fn macroFbm(p: vec2f) -> f32 {
    return 0.5 * macroNoise(p) + 0.3 * macroNoise(p * 2.03 + 17.1) + 0.2 * macroNoise(p * 4.01 + 41.7);
}
// The second sample's coordinates: rotated (3-4-5) and 0.87 times the size.
fn macroSecondUV(uv: vec2f) -> vec2f {
    return vec2f(0.8 * uv.x - 0.6 * uv.y, 0.6 * uv.x + 0.8 * uv.y) * 0.87 + vec2f(0.37, 0.71);
}
// How much of the second sample shows (patches about two repeats across).
fn macroBlend(uv: vec2f) -> f32 {
    return smoothstep(0.4, 0.6, macroFbm(uv * 0.45 + 7.7));
}
// Brightness and warmth drifting over about three repeats.
fn macroTint(uv: vec2f, strength: f32) -> vec3f {
    let b = macroFbm(uv * 0.33) - 0.5;
    let w = macroFbm(uv * 0.33 + 31.3) - 0.5;
    return (1.0 + strength * 1.2 * b) * vec3f(1.0 + strength * 0.6 * w, 1.0, 1.0 - strength * 0.6 * w);
}

// As worldMappingFrame() in default.wgsl (the raster renderer's box mapping).
fn worldMappingFrame(N: vec3f, zUp: bool) -> mat2x3f {
    let U = select(vec3f(0.0, 1.0, 0.0), vec3f(0.0, 0.0, 1.0), zUp);
    let nu = dot(N, U);
    if (abs(nu) > 0.7071) {
        return mat2x3f(vec3f(1.0, 0.0, 0.0), select(vec3f(0.0, 0.0, 1.0), vec3f(0.0, -1.0, 0.0), zUp));
    }
    let h = normalize(N - U * nu);
    return mat2x3f(cross(U, h), -U);
}

fn worldMappingUV(P: vec3f, N: vec3f, size: f32, zUp: bool) -> vec2f {
    let tb = worldMappingFrame(N, zUp);
    return vec2f(dot(P, tb[0]), dot(P, tb[1])) / size;
}

// PCG random numbers, one stream per pixel and sample.
fn pcg(state: ptr<function, u32>) -> u32 {
    *state = *state * 747796405u + 2891336453u;
    let s = *state;
    let word = ((s >> ((s >> 28u) + 4u)) ^ s) * 277803737u;
    return (word >> 22u) ^ word;
}
fn rand01(state: ptr<function, u32>) -> f32 {
    return min(f32(pcg(state)) * (1.0 / 4294967296.0), ALMOST_ONE);
}

fn hashU(xIn: u32) -> u32 {
    var x = xIn;
    x ^= x >> 16u;
    x *= 0x7feb352du;
    x ^= x >> 15u;
    x *= 0x846ca68bu;
    x ^= x >> 16u;
    return x;
}
fn sobolSecond(iIn: u32) -> u32 {
    var r = 0u;
    var i = iIn;
    var v = 1u << 31u;
    loop {
        if (i == 0u) { break; }
        if ((i & 1u) != 0u) { r ^= v; }
        i >>= 1u;
        v ^= v >> 1u;
    }
    return r;
}
fn laineKarras(xIn: u32, seed: u32) -> u32 {
    var x = xIn + seed;
    x ^= x * 0x6c50b47cu;
    x ^= x * 0xb82f1e52u;
    x ^= x * 0xc7afe638u;
    x ^= x * 0x8d22f6e6u;
    return x;
}
fn owenScramble(x: u32, seed: u32) -> u32 {
    return reverseBits(laineKarras(reverseBits(x), seed));
}

struct PathSampler {
    pixelSeed: u32,
    index: u32,
    mode: u32,
    rng: u32,
}

fn sample2D(s: ptr<function, PathSampler>, dim: u32) -> vec2f {
    if ((*s).mode == 0u) {
        // (A pointer to the whole variable: older WGSL takes no pointers to members.)
        var state = (*s).rng;
        let a = rand01(&state);
        let b = rand01(&state);
        (*s).rng = state;
        return vec2f(a, b);
    }
    let seed = hashU((*s).pixelSeed ^ hashU(dim * 0x9e3779b9u + 0x632be5abu));
    let i = owenScramble((*s).index, seed);
    let x = owenScramble(reverseBits(i), hashU(seed ^ 0xa511e9b3u));
    let y = owenScramble(sobolSecond(i), hashU(seed ^ 0x63d83595u));
    return min(vec2f(f32(x), f32(y)) * (1.0 / 4294967296.0), vec2f(ALMOST_ONE));
}

const DIM_CAMERA: u32 = 0u;
const DIMS_PER_VERTEX: u32 = 8u;
const DIM_BSDF: u32 = 0u;
const DIM_ROULETTE: u32 = 1u;
const DIM_ENV: u32 = 2u;
const DIM_LIGHTS: u32 = 3u;
const DIM_EMISSIVE: u32 = 7u;
const DIM_LENS: u32 = 1u;
fn vertexDim(pathVertex: u32, offset: u32) -> u32 {
    return 2u + pathVertex * DIMS_PER_VERTEX + offset;
}

// ---------------------------------------------------------------------------
// Environment importance sampling (the table at the start of `lights`)
// ---------------------------------------------------------------------------
fn envCdf(i: u32) -> f32 { return tablePair(u.webOffsets.y, i).x; }
fn envPdfAt(i: u32) -> f32 { return tablePair(u.webOffsets.y, i).y; }

fn cubeDirection(face: u32, uv: vec2f) -> vec3f {
    switch (face) {
        case 0u: { return vec3f(1.0, -uv.y, -uv.x); }
        case 1u: { return vec3f(-1.0, -uv.y, uv.x); }
        case 2u: { return vec3f(uv.x, 1.0, uv.y); }
        case 3u: { return vec3f(uv.x, -1.0, -uv.y); }
        case 4u: { return vec3f(uv.x, -uv.y, 1.0); }
        default: { return vec3f(-uv.x, -uv.y, -1.0); }
    }
}

struct FaceUV {
    face: u32,
    uv: vec2f,
}

fn cubeFace(d: vec3f) -> FaceUV {
    let a = abs(d);
    if (a.x >= a.y && a.x >= a.z) {
        return FaceUV(select(1u, 0u, d.x > 0.0), vec2f(select(d.z, -d.z, d.x > 0.0), -d.y) / a.x);
    }
    if (a.y >= a.z) {
        return FaceUV(select(3u, 2u, d.y > 0.0), vec2f(d.x, select(-d.z, d.z, d.y > 0.0)) / a.y);
    }
    return FaceUV(select(5u, 4u, d.z > 0.0), vec2f(select(-d.x, d.x, d.z > 0.0), -d.y) / a.z);
}

fn environmentPdf(R: u32, d: vec3f) -> f32 {
    let fu = cubeFace(d);
    let t = min(vec2u((fu.uv * 0.5 + 0.5) * f32(R)), vec2u(R - 1u));
    let p = envPdfAt((fu.face * R + t.y) * R + t.x);
    return p * f32(R * R) * 0.25 * pow(1.0 + dot(fu.uv, fu.uv), 1.5);
}

struct DirPdf {
    dir: vec3f,
    pdf: f32,
}

fn sampleEnvironment(R: u32, s: vec2f) -> DirPdf {
    let x = s.x;
    var lo = 0u;
    var hi = 6u * R * R - 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (envCdf(mid) > x) { hi = mid; } else { lo = mid + 1u; }
    }
    let t = lo;
    let before = select(0.0, envCdf(t - 1u), t > 0u);
    let inTexel = vec2f(clamp((x - before) / max(envPdfAt(t), 1e-30), 0.0, ALMOST_ONE), s.y);
    let face = t / (R * R);
    let rest = t - face * R * R;
    let uv = (vec2f(f32(rest % R), f32(rest / R)) + inTexel) / f32(R) * 2.0 - 1.0;
    let pdf = envPdfAt(t) * f32(R * R) * 0.25 * pow(1.0 + dot(uv, uv), 1.5);
    return DirPdf(normalize(cubeDirection(face, uv)), pdf);
}

// ---------------------------------------------------------------------------
// Light portals (3 vec4s each in sceneData from u.webOffsets.z)
// ---------------------------------------------------------------------------
struct Portal {
    corner: vec4f,
    axisX: vec4f,
    axisY: vec4f,
}

fn portalAt(i: u32) -> Portal {
    let base = u.webOffsets.z + 3u * i;
    return Portal(sceneData[base], sceneData[base + 1u], sceneData[base + 2u]);
}

const MAX_PORTALS: u32 = 32u;
const PORTAL_SHARE: f32 = 0.8;
const PORTAL_MIN_SOLID_ANGLE: f32 = 1e-4;

struct SphericalRect {
    o: vec3f,
    x: vec3f,
    y: vec3f,
    z: vec3f,
    z0: f32,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    b0: f32,
    b1: f32,
    k: f32,
    S: f32,
}

fn sphericalRect(portal: Portal, o: vec3f) -> SphericalRect {
    var r: SphericalRect;
    r.o = o;
    r.x = portal.axisX.xyz;
    r.y = portal.axisY.xyz;
    r.z = cross(r.x, r.y);
    let d = portal.corner.xyz - o;
    r.z0 = dot(d, r.z);
    if (r.z0 > 0.0) {
        r.z = -r.z;
        r.z0 = -r.z0;
    }
    r.x0 = dot(d, r.x);
    r.y0 = dot(d, r.y);
    r.x1 = r.x0 + portal.axisX.w;
    r.y1 = r.y0 + portal.axisY.w;
    r.S = 0.0;
    r.b0 = 0.0;
    r.b1 = 0.0;
    r.k = 0.0;
    if (r.z0 > -1e-6) { return r; }
    let v00 = vec3f(r.x0, r.y0, r.z0);
    let v01 = vec3f(r.x0, r.y1, r.z0);
    let v10 = vec3f(r.x1, r.y0, r.z0);
    let v11 = vec3f(r.x1, r.y1, r.z0);
    let n0 = normalize(cross(v00, v10));
    let n1 = normalize(cross(v10, v11));
    let n2 = normalize(cross(v11, v01));
    let n3 = normalize(cross(v01, v00));
    let g0 = acos(clamp(-dot(n0, n1), -1.0, 1.0));
    let g1 = acos(clamp(-dot(n1, n2), -1.0, 1.0));
    let g2 = acos(clamp(-dot(n2, n3), -1.0, 1.0));
    let g3 = acos(clamp(-dot(n3, n0), -1.0, 1.0));
    r.b0 = n0.z;
    r.b1 = n2.z;
    r.k = 2.0 * PI - g2 - g3;
    r.S = max(g0 + g1 - r.k, 0.0);
    return r;
}

fn sampleSphericalRect(r: SphericalRect, uu: vec2f) -> vec3f {
    let au = uu.x * r.S + r.k;
    let sau = sin(au);
    let fu = (cos(au) * r.b0 - r.b1) / select(1e-12, sau, abs(sau) > 1e-12);
    let cu = clamp(select(-1.0, 1.0, fu > 0.0) / sqrt(fu * fu + r.b0 * r.b0), -1.0, 1.0);
    let xu = clamp(-(cu * r.z0) / max(sqrt(1.0 - cu * cu), 1e-12), r.x0, r.x1);
    let d2 = xu * xu + r.z0 * r.z0;
    let h0 = r.y0 / sqrt(d2 + r.y0 * r.y0);
    let h1 = r.y1 / sqrt(d2 + r.y1 * r.y1);
    let hv = h0 + uu.y * (h1 - h0);
    let hv2 = hv * hv;
    let yv = select(r.y1, hv * sqrt(d2) / sqrt(1.0 - hv2), hv2 < 1.0 - 1e-6);
    return normalize(xu * r.x + yv * r.y + r.z0 * r.z);
}

fn portalHit(portal: Portal, o: vec3f, l: vec3f) -> bool {
    let nz = cross(portal.axisX.xyz, portal.axisY.xyz);
    let denom = dot(l, nz);
    if (abs(denom) < 1e-8) { return false; }
    let t = dot(portal.corner.xyz - o, nz) / denom;
    if (t <= 0.0) { return false; }
    let q = o + l * t - portal.corner.xyz;
    let a = dot(q, portal.axisX.xyz);
    let b = dot(q, portal.axisY.xyz);
    return a >= 0.0 && a <= portal.axisX.w && b >= 0.0 && b <= portal.axisY.w;
}

struct SkyLights {
    envR: u32,
    portalCount: u32,
}

fn portalSolidAngle(i: u32, o: vec3f) -> f32 {
    let S = sphericalRect(portalAt(i), o).S;
    return select(0.0, S, S >= PORTAL_MIN_SOLID_ANGLE);
}

fn portalShare(sky: SkyLights, total: f32) -> f32 {
    if (total <= 0.0) { return 0.0; }
    return select(1.0, PORTAL_SHARE, sky.envR > 0u);
}

fn skyLightPdf(sky: SkyLights, o: vec3f, l: vec3f) -> f32 {
    var total = 0.0;
    var hit = 0.0;
    for (var i = 0u; i < sky.portalCount; i++) {
        let S = portalSolidAngle(i, o);
        total += S;
        if (S > 0.0 && portalHit(portalAt(i), o, l)) { hit += 1.0; }
    }
    let share = portalShare(sky, total);
    var pdf = select(0.0, share * hit / total, share > 0.0);
    if (sky.envR > 0u && share < 1.0) { pdf += (1.0 - share) * environmentPdf(sky.envR, l); }
    return pdf;
}

fn sampleSkyLight(sky: SkyLights, o: vec3f, uu: vec2f) -> DirPdf {
    var total = 0.0;
    for (var i = 0u; i < sky.portalCount; i++) { total += portalSolidAngle(i, o); }
    let share = portalShare(sky, total);
    if (share <= 0.0 && sky.envR == 0u) {
        return DirPdf(vec3f(0.0, 0.0, 1.0), 0.0);
    }
    var l: vec3f;
    if (uu.x < share) {
        var x = uu.x / share * total;
        var chosen = 0u;
        var S = 0.0;
        for (var i = 0u; i < sky.portalCount; i++) {
            S = portalSolidAngle(i, o);
            chosen = i;
            if (S > 0.0 && x < S) { break; }
            x -= S;
        }
        let r = sphericalRect(portalAt(chosen), o);
        l = sampleSphericalRect(r, vec2f(clamp(x / max(S, 1e-30), 0.0, ALMOST_ONE), uu.y));
    } else {
        l = sampleEnvironment(sky.envR, vec2f(min((uu.x - share) / (1.0 - share), ALMOST_ONE), uu.y)).dir;
    }
    return DirPdf(l, skyLightPdf(sky, o, l));
}

fn basisT(n: vec3f) -> vec3f {
    let helper = select(vec3f(1.0, 0.0, 0.0), vec3f(0.0, 0.0, 1.0), abs(n.z) < 0.999);
    return normalize(cross(helper, n));
}

fn cosineSample(n: vec3f, u1: f32, u2: f32) -> vec3f {
    let t = basisT(n);
    let b = cross(n, t);
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    return normalize(t * (r * cos(phi)) + b * (r * sin(phi)) + n * sqrt(max(0.0, 1.0 - u1)));
}

fn ggxHalfVector(n: vec3f, alpha: f32, u1: f32, u2: f32) -> vec3f {
    let t = basisT(n);
    let b = cross(n, t);
    let phi = 2.0 * PI * u1;
    let cosTheta = sqrt((1.0 - u2) / (1.0 + (alpha * alpha - 1.0) * u2));
    let sinTheta = sqrt(max(0.0, 1.0 - cosTheta * cosTheta));
    return normalize(t * (sinTheta * cos(phi)) + b * (sinTheta * sin(phi)) + n * cosTheta);
}

fn ggxD(NdotH: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    let d = NdotH * NdotH * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn smithG1(NdotX: f32, alpha: f32) -> f32 {
    let a2 = alpha * alpha;
    return 2.0 * NdotX / (NdotX + sqrt(a2 + (1.0 - a2) * NdotX * NdotX));
}

fn fresnelSchlick(f0: vec3f, cosTheta: f32) -> vec3f {
    return f0 + (1.0 - f0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
}

fn brdf(n: vec3f, v: vec3f, l: vec3f, albedo: vec3f, metallic: f32, alpha: f32, f0: vec3f) -> vec3f {
    let NdotL = dot(n, l);
    let NdotV = max(dot(n, v), 1e-4);
    if (NdotL <= 0.0) { return vec3f(0.0); }
    let h = normalize(v + l);
    let NdotH = max(dot(n, h), 0.0);
    let F = fresnelSchlick(f0, max(dot(v, h), 0.0));
    let specular = F * ggxD(NdotH, alpha) * smithG1(NdotV, alpha) * smithG1(NdotL, alpha) / (4.0 * NdotV * NdotL);
    let diffuse = (1.0 - F) * (1.0 - metallic) * albedo / PI;
    return diffuse + specular;
}

fn toneMapAces(color: vec3f) -> vec3f {
    let i0 = vec3f(0.59719, 0.35458, 0.04823);
    let i1 = vec3f(0.07600, 0.90834, 0.01566);
    let i2 = vec3f(0.02840, 0.13383, 0.83777);
    var v = vec3f(dot(i0, color), dot(i1, color), dot(i2, color));
    v = (v * (v + 0.0245786) - 0.000090537) / (v * (0.983729 * v + 0.4329510) + 0.238081);
    let o0 = vec3f(1.60475, -0.53108, -0.07367);
    let o1 = vec3f(-0.10208, 1.10813, -0.00605);
    let o2 = vec3f(-0.00327, -0.07276, 1.07602);
    return clamp(vec3f(dot(o0, v), dot(o1, v), dot(o2, v)), vec3f(0.0), vec3f(1.0));
}

fn toneMapAgx(color: vec3f) -> vec3f {
    let i0 = vec3f(0.842479062253094, 0.0784335999999992, 0.0792237451477643);
    let i1 = vec3f(0.0423282422610123, 0.878468636469772, 0.0791661274605434);
    let i2 = vec3f(0.0423756549057051, 0.0784336, 0.879142973793104);
    var v = vec3f(dot(i0, color), dot(i1, color), dot(i2, color));
    let minEv = -12.47393;
    let maxEv = 4.026069;
    v = (clamp(log2(max(v, vec3f(1e-10))), vec3f(minEv), vec3f(maxEv)) - minEv) / (maxEv - minEv);
    let v2 = v * v;
    let v4 = v2 * v2;
    v = 15.5 * v4 * v2 - 40.14 * v4 * v + 31.96 * v4 - 6.868 * v2 * v + 0.4298 * v2 + 0.1191 * v - 0.00232;
    let o0 = vec3f(1.19687900512017, -0.0980208811401368, -0.0990297440797205);
    let o1 = vec3f(-0.0528968517574562, 1.15190312990417, -0.0989611768448433);
    let o2 = vec3f(-0.0529716355144438, -0.0980434501171241, 1.15107367264116);
    v = vec3f(dot(o0, v), dot(o1, v), dot(o2, v));
    return pow(clamp(v, vec3f(0.0), vec3f(1.0)), vec3f(2.2));
}

fn toneMapKhronosPbrNeutral(colorIn: vec3f) -> vec3f {
    var color = colorIn;
    let startCompression = 0.8 - 0.04;
    let desaturation = 0.15;
    let x = min(color.r, min(color.g, color.b));
    let offset = select(0.04, x - 6.25 * x * x, x < 0.08);
    color -= offset;
    let peak = max(color.r, max(color.g, color.b));
    if (peak < startCompression) { return color; }
    let d = 1.0 - startCompression;
    let newPeak = 1.0 - d * d / (peak + d - startCompression);
    color *= newPeak / peak;
    let g = 1.0 - 1.0 / (desaturation * (peak - newPeak) + 1.0);
    return mix(color, vec3f(newPeak), g);
}

fn brdfSampled(n: vec3f, v: vec3f, l: vec3f, albedo: vec3f, metallic: f32, alpha: f32, f0: vec3f) -> vec3f {
    let NdotL = dot(n, l);
    let NdotV = max(dot(n, v), 1e-4);
    if (NdotL <= 0.0) { return vec3f(0.0); }
    let h = normalize(v + l);
    let NdotH = max(dot(n, h), 0.0);
    let F = fresnelSchlick(f0, max(dot(v, h), 0.0));
    let specular = F * ggxD(NdotH, alpha) * smithG1(NdotV, alpha) * smithG1(NdotL, alpha) / (4.0 * NdotV * NdotL);
    let diffuse = (1.0 - fresnelSchlick(f0, NdotV)) * (1.0 - metallic) * albedo / PI;
    return diffuse + specular;
}

fn bsdfPdf(n: vec3f, v: vec3f, l: vec3f, alpha: f32, specularWeight: f32) -> f32 {
    let NdotL = dot(n, l);
    if (NdotL <= 0.0) { return 0.0; }
    let h = normalize(v + l);
    let NdotH = max(dot(n, h), 1e-4);
    let VdotH = max(dot(v, h), 1e-4);
    return specularWeight * ggxD(NdotH, alpha) * NdotH / (4.0 * VdotH) + (1.0 - specularWeight) * NdotL / PI;
}

fn powerHeuristic(a: f32, b: f32) -> f32 {
    let a2 = a * a;
    let b2 = b * b;
    return select(0.0, a2 / (a2 + b2), a2 + b2 > 0.0);
}

const MIRROR_ROUGHNESS: f32 = 0.15;
const MASK_OPAQUE: u32 = 1u;
const MASK_GLASS: u32 = 2u;
const MASK_CATCHER: u32 = 4u;

fn maxComponent(c: vec3f) -> f32 {
    return max(c.r, max(c.g, c.b));
}

// Not a number or infinite (WGSL has no isnan; compilers may fold x != x).
fn notFinite(c: vec3f) -> bool {
    let bits = bitcast<vec3u>(c) & vec3u(0x7f800000u);
    return any(bits == vec3u(0x7f800000u));
}

// ---------------------------------------------------------------------------
// Emissive triangles (4 vec4s each in sceneData from u.webOffsets.w; their
// distribution from u.webOffsets2.x, cdf and pdf pairs)
// ---------------------------------------------------------------------------
struct EmissiveTri {
    v0: vec4f,
    e1: vec4f,
    e2: vec4f,
    radiance: vec4f,
}

fn emissiveAt(i: u32) -> EmissiveTri {
    let base = u.webOffsets.w + 4u * i;
    return EmissiveTri(sceneData[base], sceneData[base + 1u], sceneData[base + 2u], sceneData[base + 3u]);
}
fn lightCdf(i: u32) -> f32 { return tablePair(u.webOffsets2.x, i).x; }
fn lightPdfAt(i: u32) -> f32 { return tablePair(u.webOffsets2.x, i).y; }

struct Inverted {
    index: u32,
    remainder: f32,
}

fn invertLightCdf(count: u32, x: f32) -> Inverted {
    var lo = 0u;
    var hi = count - 1u;
    loop {
        if (lo >= hi) { break; }
        let mid = (lo + hi) / 2u;
        if (lightCdf(mid) > x) { hi = mid; } else { lo = mid + 1u; }
    }
    let before = select(0.0, lightCdf(lo - 1u), lo > 0u);
    return Inverted(lo, clamp((x - before) / max(lightPdfAt(lo), 1e-30), 0.0, ALMOST_ONE));
}

// ---------------------------------------------------------------------------
// Tracing, with alpha-masked materials (glTF MASK) tested on the closest hit
// ---------------------------------------------------------------------------
fn alphaPasses(instance: u32, primitive: u32, bary: vec2f) -> bool {
    let inst = instanceAt(instance);
    let mat = materialAt(inst.material);
    if (mat.alphaCutoff <= 0.0) { return true; }
    var alpha = mat.baseColor.a;
    if (mat.texture >= 0 && mat.worldMapping <= 0.0) {
        let t = (inst.normalOffset + primitive) * TRI_STRIDE;
        let ta = tri[t + 1u];
        let tb = tri[t + 2u];
        if (tb.z > 0.5) {
            let corner = vec3f(1.0 - bary.x - bary.y, bary.x, bary.y);
            var uv = ta.xy * corner.x + ta.zw * corner.y + tb.xy * corner.z;
            if (mat.uvRow0.w > 0.5) { uv = vec2f(dot(mat.uvRow0.xyz, vec3f(uv, 1.0)), dot(mat.uvRow1.xyz, vec3f(uv, 1.0))); }
            alpha *= sampleTexture(mat.texture, uv).a;
        }
    }
    return alpha >= mat.alphaCutoff;
}

struct TraceHit {
    hit: bool,
    distance: f32,
    instance: u32,
    primitive: u32,
    bary: vec2f,
}

const MAX_ALPHA_RETRACES: u32 = 16u;

fn traceRay(origin: vec3f, direction: vec3f, tMin: f32, tMax: f32, mask: u32) -> TraceHit {
    var r: CampelloRay;
    r.origin = origin;
    r.direction = direction;
    r.tMin = tMin;
    r.tMax = tMax;
    for (var attempt = 0u; attempt <= MAX_ALPHA_RETRACES; attempt++) {
        let h = campello_traceRay(scene, r, CAMPELLO_RAY_FLAG_NONE, mask);
        if (h.kind != CAMPELLO_HIT_TRIANGLE) { break; }
        if (u.webOffsets2.y == 0u || alphaPasses(h.instanceIndex, h.primitiveIndex, h.barycentrics)) {
            return TraceHit(true, h.t, h.instanceIndex, h.primitiveIndex, h.barycentrics);
        }
        r.tMin = h.t + max(1e-5, h.t * 1e-6);  // past the cut-out point
    }
    return TraceHit(false, 0.0, 0u, 0u, vec2f(0.0));
}

// Anything opaque between origin and tMax along l.
fn occluded(origin: vec3f, l: vec3f, tMin: f32, tMax: f32, mask: u32) -> bool {
    if (u.webOffsets2.y != 0u) { return traceRay(origin, l, tMin, tMax, mask).hit; }
    var r: CampelloRay;
    r.origin = origin;
    r.direction = l;
    r.tMin = tMin;
    r.tMax = tMax;
    return campello_traceRayAny(scene, r, CAMPELLO_RAY_FLAG_NONE, mask);
}

fn worldFaceNormal(inst: InstanceInfo, primitive: u32) -> vec3f {
    let on = tri[(inst.normalOffset + primitive) * TRI_STRIDE].xyz;
    return normalize(vec3f(dot(inst.normalMatrix0.xyz, on), dot(inst.normalMatrix1.xyz, on), dot(inst.normalMatrix2.xyz, on)));
}

fn shadowTransmittance(originIn: vec3f, l: vec3f, maxDistance: f32) -> vec3f {
    if (occluded(originIn, l, 1e-4, maxDistance, MASK_OPAQUE)) { return vec3f(0.0); }
    var origin = originIn;
    var remaining = maxDistance;
    var transmittance = vec3f(1.0);
    for (var pane = 0u; pane < 8u; pane++) {
        let g = traceRay(origin, l, 1e-4, remaining, MASK_GLASS);
        if (!g.hit) { return transmittance; }
        let gi = instanceAt(g.instance);
        let gm = materialAt(gi.material);
        let gn = worldFaceNormal(gi, g.primitive);
        let gf0 = pow((gm.ior - 1.0) / (gm.ior + 1.0), 2.0);
        let gF = gf0 + (1.0 - gf0) * pow(clamp(1.0 - abs(dot(gn, l)), 0.0, 1.0), 5.0);
        let tint = select(gm.baseColor.rgb, gm.baseColor.rgb * gm.average.rgb, gm.texture >= 0);
        transmittance *= tint * (gm.transmission * (1.0 - gF));
        origin = origin + l * (g.distance + 1e-3);
        remaining -= g.distance + 1e-3;
        if (remaining <= 1e-4) { return transmittance; }
    }
    return vec3f(0.0);
}

fn addLight(radiance: ptr<function, vec3f>, cIn: vec3f, depth: u32, clampMax: f32) {
    var c = cIn;
    if (clampMax > 0.0 && depth >= 2u) {
        let m = maxComponent(c);
        if (m > clampMax) { c *= clampMax / m; }
    }
    *radiance += c;
}

// A direction in a directional light's disc (sample ls).
fn sunSample(light: u32, ls: vec2f) -> vec3f {
    let d = u.sunDirection[light].xyz;
    let st = basisT(d);
    let sb = cross(d, st);
    let cosMax = u.sunDirection[light].w;
    let cosT = 1.0 - ls.x * (1.0 - cosMax);
    let sinT = sqrt(max(0.0, 1.0 - cosT * cosT));
    let phi = 2.0 * PI * ls.y;
    return normalize(st * (sinT * cos(phi)) + sb * (sinT * sin(phi)) + d * cosT);
}

@compute @workgroup_size(8, 8)
fn pathTrace(@builtin(global_invocation_id) gridPosition: vec3u) {
    let gid = vec2u(gridPosition.x, gridPosition.y + u.lights.y);
    if (gid.x >= u.size.x || gid.y >= u.size.y || u.size.w > 1u) { return; }
    let firstSample = u32(u.params.w);
    let pixel = gid.y * u.size.x + gid.x;
    let pixels = u.size.x * u.size.y;
    var before = vec4f(0.0);
    var momentBefore = 0.0;
    if (firstSample != 0u) {
        before = accum[pixel];
        momentBefore = aux[2u * pixels + pixel].x;
    }
    var samplesNow = max(u.envSampling.w, 1u);
    if (u.tuning.z > 0.0 && before.w >= max(u.tuning.w, 2.0)) {
        let n = before.w;
        let mean = dot(before.rgb, vec3f(0.2126, 0.7152, 0.0722)) / n;
        let variance = max(momentBefore / n - mean * mean, 0.0) * n / (n - 1.0);
        let shown = max(mean, 0.05 / exp2(u.params.y));
        if (sqrt(variance / n) / shown < u.tuning.z) {
            samplesNow = 0u;
            atomicAdd(&outWords[0], 1u);
        }
    }
    var radianceSum = vec3f(0.0);
    var momentSum = 0.0;
    var albedoSum = vec3f(0.0);
    var normalSum = vec3f(0.0);
    let maxBounces = u32(u.params.z);
    let indirectClamp = u.tuning.x;
    let envIntensity = u.params.x;
    let envR = u.envSampling.x;
    let skyLights = SkyLights(envR, min(u.envSampling.y, MAX_PORTALS));
    let envSampled = (envR > 0u || skyLights.portalCount > 0u) && envIntensity > 0.0;
    let emissiveCount = u.lights.x;

    for (var sampleStep = 0u; sampleStep < samplesNow; sampleStep++) {
        let sampleIndex = firstSample + sampleStep;
        var rs: PathSampler;
        rs.pixelSeed = hashU(gid.y * u.size.x + gid.x + 0x5bd1e995u);
        rs.index = sampleIndex;
        rs.mode = select(0u, 1u, u.tuning.y > 0.5);
        rs.rng = (gid.y * u.size.x + gid.x) * 9781u + sampleIndex * 6271u + 1u;
        var state = rs.rng;
        _ = pcg(&state);
        rs.rng = state;

        let jitter = sample2D(&rs, DIM_CAMERA);
        let ndc = vec2f((f32(gid.x) + jitter.x) / f32(u.size.x) * 2.0 - 1.0,
                        1.0 - (f32(gid.y) + jitter.y) / f32(u.size.y) * 2.0);
        var origin: vec3f;
        var direction: vec3f;
        if (u.size.w == 1u) {
            let lon = (ndc.x * 0.5) * 2.0 * PI;
            let lat = ndc.y * 0.5 * PI;
            origin = u.cameraPos.xyz;
            direction = normalize(u.cameraForward.xyz * (cos(lat) * cos(lon)) + u.cameraRight.xyz * (cos(lat) * sin(lon)) +
                                  u.cameraUp.xyz * sin(lat));
        } else {
            let nearPoint = u.invViewProj * vec4f(ndc, 0.0, 1.0);
            origin = nearPoint.xyz / nearPoint.w;
            direction = normalize(origin - u.cameraPos.xyz);
            if (u.camera.x > 0.0) {
                let l = sample2D(&rs, DIM_LENS) * 2.0 - 1.0;
                var r = 0.0;
                var phi = 0.0;
                if (any(l != vec2f(0.0))) {
                    if (abs(l.x) > abs(l.y)) {
                        r = l.x;
                        phi = PI / 4.0 * (l.y / l.x);
                    } else {
                        r = l.y;
                        phi = PI / 2.0 - PI / 4.0 * (l.x / l.y);
                    }
                }
                let forward = u.cameraForward.xyz;
                let along = max(dot(direction, forward), 1e-6);
                let focus = u.cameraPos.xyz + direction * (u.camera.y / along);
                let lens = u.cameraPos.xyz + (u.cameraRight.xyz * cos(phi) + u.cameraUp.xyz * sin(phi)) * (r * u.camera.x);
                let nearAlong = dot(origin - u.cameraPos.xyz, forward);
                direction = normalize(focus - lens);
                origin = lens + direction * (nearAlong / max(dot(direction, forward), 1e-6));
            }
        }
        if (notFinite(direction)) { direction = vec3f(0.0, 0.0, -1.0); }
        var firstAlbedo = vec3f(0.0);
        var firstNormal = vec3f(0.0);
        var guided = false;
        var guideTint = vec3f(1.0);
        var mirrorAlbedo = vec3f(0.0);
        var mirrorNormal = vec3f(0.0);
        var mirrored = false;

        var radiance = vec3f(0.0);
        var throughput = vec3f(1.0);
        var scatters = 0u;
        var glassLeft = 8u;
        var misBsdfPdf = 0.0;
        var misOrigin = vec3f(0.0);
        var pathVertex = 0u;
        var caught = false;
        var bounce = 0u;
        loop {
            if (bounce > maxBounces) { break; }
            var mask = MASK_OPAQUE | MASK_GLASS;
            if (bounce == 0u && !caught) { mask |= MASK_CATCHER; }
            let hit = traceRay(origin, direction, 1e-4, 1e30, mask);
            if (!hit.hit) {
                if (bounce == 0u && u.size.z == 0u) {
                    radiance += throughput * u.clearColor.rgb;
                } else {
                    let scale = select(envIntensity, 1.0, bounce == 0u);
                    let sky = textureSampleLevel(environment, envSampler, direction, 0.0).rgb * scale;
                    var weight = 1.0;
                    if (envSampled && misBsdfPdf > 0.0) {
                        weight = powerHeuristic(misBsdfPdf, skyLightPdf(skyLights, misOrigin, direction));
                    }
                    addLight(&radiance, throughput * sky * weight, scatters, indirectClamp);
                    if (!guided) { firstAlbedo = clamp(sky * guideTint, vec3f(0.0), vec3f(1.0)); }
                }
                if (!guided && bounce == 0u && u.size.z == 0u) { firstAlbedo = clamp(u.clearColor.rgb, vec3f(0.0), vec3f(1.0)); }
                guided = true;
                break;
            }
            let inst = instanceAt(hit.instance);
            let mat = materialAt(inst.material);
            let ng0 = worldFaceNormal(inst, hit.primitive);
            let backFace = dot(ng0, direction) > 0.0;
            let ng = select(ng0, -ng0, backFace);
            let p = origin + direction * hit.distance;
            let v = -direction;
            // A shadow catcher, seen from the camera.
            if (mat.unlit > 1.5) {
                var shadowed = 0.0;
                for (var light = 0u; light < 4u; light++) {
                    if (u.sunRadiance[light].w < 0.5) { continue; }
                    let l = sunSample(light, sample2D(&rs, vertexDim(pathVertex, DIM_LIGHTS + light)));
                    if (dot(ng0, l) > 0.0) {
                        if (occluded(p + ng0 * 1e-3, l, 1e-4, 1e30, MASK_OPAQUE)) { shadowed = 1.0; }
                    }
                    break;
                }
                throughput *= 1.0 - mat.baseColor.a * shadowed;
                origin = p + direction * 1e-3;
                caught = true;
                pathVertex += 1u;
                continue;  // the same bounce
            }
            let t = (inst.normalOffset + hit.primitive) * TRI_STRIDE;
            let corner = vec3f(1.0 - hit.bary.x - hit.bary.y, hit.bary.x, hit.bary.y);

            var uv = vec2f(0.0);
            var mapped = mat.worldMapping > 0.0;
            if (mapped) {
                uv = worldMappingUV(p, ng0, mat.worldMapping, mat.worldMappingUp > 0.5);
            } else {
                let ta = tri[t + 1u];
                let tb = tri[t + 2u];
                mapped = tb.z > 0.5;
                uv = ta.xy * corner.x + ta.zw * corner.y + tb.xy * corner.z;
            }
            let transformed = mat.worldMapping <= 0.0;
            var baseUV = uv;
            if (transformed && mat.uvRow0.w > 0.5) {
                baseUV = vec2f(dot(mat.uvRow0.xyz, vec3f(uv, 1.0)), dot(mat.uvRow1.xyz, vec3f(uv, 1.0)));
            }
            var albedo = mat.baseColor.rgb;
            if (mat.texture >= 0) {
                albedo = select(mat.baseColor.rgb * mat.average.rgb, mat.baseColor.rgb * sampleTexture(mat.texture, baseUV).rgb, mapped);
                if (mat.worldMapping > 0.0 && mat.macroVariation > 0.0) {
                    let second = sampleTexture(mat.texture, macroSecondUV(baseUV)).rgb;
                    albedo = mix(albedo, mat.baseColor.rgb * second, macroBlend(baseUV)) * macroTint(baseUV, mat.macroVariation);
                }
            }
            var roughness = mat.roughness;
            var metallic = mat.metallic;
            if (mapped && mat.mrTexture >= 0) {
                let mr = sampleTexture(mat.mrTexture, baseUV).rgb;
                roughness *= mr.g;
                metallic *= mr.b;
            }

            let objectShading = tri[t + 3u].xyz * corner.x + tri[t + 4u].xyz * corner.y + tri[t + 5u].xyz * corner.z;
            var n0 = vec3f(dot(inst.normalMatrix0.xyz, objectShading), dot(inst.normalMatrix1.xyz, objectShading),
                           dot(inst.normalMatrix2.xyz, objectShading));
            n0 = select(ng0, normalize(n0), length(n0) > 1e-12);
            if (mapped && mat.normalTexture >= 0) {
                var normalUV = uv;
                if (transformed && mat.normalUvRow0.w > 0.5) {
                    normalUV = vec2f(dot(mat.normalUvRow0.xyz, vec3f(uv, 1.0)), dot(mat.normalUvRow1.xyz, vec3f(uv, 1.0)));
                }
                var tn = sampleTexture(mat.normalTexture, normalUV).xyz * 2.0 - 1.0;
                tn = vec3f(tn.xy * mat.normalScale, tn.z);
                var T: vec3f;
                var B: vec3f;
                if (mat.worldMapping > 0.0) {
                    let tb = worldMappingFrame(ng0, mat.worldMappingUp > 0.5);
                    T = normalize(tb[0] - n0 * dot(n0, tb[0]));
                    B = normalize(tb[1] - n0 * dot(n0, tb[1]) - T * dot(T, tb[1]));
                } else {
                    let tangent = tri[t + 6u];
                    T = vec3f(dot(inst.model0.xyz, tangent.xyz), dot(inst.model1.xyz, tangent.xyz), dot(inst.model2.xyz, tangent.xyz));
                    T = T - n0 * dot(n0, T);
                    T = select(vec3f(0.0), normalize(T), length(T) > 1e-12);
                    B = cross(n0, T) * tangent.w;
                }
                if (any(T != vec3f(0.0))) {
                    let bent = T * tn.x + B * tn.y + n0 * tn.z;
                    if (length(bent) > 1e-12) { n0 = normalize(bent); }
                }
            }
            var n = select(n0, -n0, backFace);
            if (dot(n, ng) <= 0.0 || dot(n, v) <= 1e-4) { n = ng; }
            if (mat.unlit > 0.5) {
                addLight(&radiance, throughput * albedo, scatters, indirectClamp);
                if (!guided) {
                    firstAlbedo = clamp(albedo * guideTint, vec3f(0.0), vec3f(1.0));
                    firstNormal = n;
                    guided = true;
                }
                break;
            }
            {
                var weight = 1.0;
                let emits = !backFace || mat.doubleSided > 0.5;
                if (emits && emissiveCount > 0u && inst.lightOffset > 0u && misBsdfPdf > 0.0 && any(mat.emissive.rgb > vec3f(0.0))) {
                    let index = inst.lightOffset - 1u + hit.primitive;
                    let area = emissiveAt(index).radiance.w;
                    let cosL = abs(dot(ng0, direction));
                    let toHit = p - misOrigin;
                    if (area > 0.0 && cosL > 1e-6) {
                        weight = powerHeuristic(misBsdfPdf, lightPdfAt(index) / area * dot(toHit, toHit) / cosL);
                    }
                }
                if (emits) { addLight(&radiance, throughput * mat.emissive.rgb * weight, scatters, indirectClamp); }
            }

            // Thin glass: Fresnel reflection, else straight through, tinted.
            if (mat.transmission > 0.0) {
                let f0 = pow((mat.ior - 1.0) / (mat.ior + 1.0), 2.0);
                let F = f0 + (1.0 - f0) * pow(clamp(1.0 - dot(n, v), 0.0, 1.0), 5.0);
                let transmit = mat.transmission * (1.0 - F);
                if (sample2D(&rs, vertexDim(pathVertex, DIM_BSDF)).x < transmit) {
                    throughput *= albedo;
                    origin = p + direction * 1e-3;
                } else {
                    direction = reflect(direction, n);
                    origin = p + ng * 1e-3;
                    misBsdfPdf = 0.0;
                }
                pathVertex += 1u;
                // Panes don't spend bounces, up to glassLeft crossings.
                if (glassLeft > 0u) {
                    glassLeft -= 1u;
                } else {
                    bounce += 1u;
                }
                continue;
            }

            let mirror = roughness < MIRROR_ROUGHNESS;
            if (!guided && !mirror) {
                firstAlbedo = clamp(albedo * guideTint, vec3f(0.0), vec3f(1.0));
                firstNormal = n;
                guided = true;
            }
            let alpha = max(roughness * roughness, 0.002);
            let f0 = mix(vec3f(0.04), albedo, metallic);
            let Fv = fresnelSchlick(f0, max(dot(n, v), 0.0));
            let specularWeight = clamp((Fv.r + Fv.g + Fv.b) / 3.0 + metallic * 0.5, 0.05, 0.95);

            for (var light = 0u; light < 4u; light++) {
                if (u.sunRadiance[light].w < 0.5) { continue; }
                let l = sunSample(light, sample2D(&rs, vertexDim(pathVertex, DIM_LIGHTS + light)));
                let NdotL = dot(n, l);
                if (NdotL > 0.0 && dot(ng, l) > 0.0) {
                    if (!occluded(p + ng * 1e-3, l, 1e-4, 1e30, MASK_OPAQUE)) {
                        addLight(&radiance, throughput * brdf(n, v, l, albedo, metallic, alpha, f0) * u.sunRadiance[light].rgb * NdotL,
                                 scatters + 1u, indirectClamp);
                    }
                }
            }

            let shadingOrigin = p + ng * 1e-3;
            if (envSampled) {
                let ls = sampleSkyLight(skyLights, shadingOrigin, sample2D(&rs, vertexDim(pathVertex, DIM_ENV)));
                let l = ls.dir;
                let NdotL = dot(n, l);
                if (NdotL > 0.0 && dot(ng, l) > 0.0 && ls.pdf > 0.0) {
                    let transmittance = shadowTransmittance(shadingOrigin, l, 1e30);
                    if (any(transmittance > vec3f(0.0))) {
                        let weight = select(powerHeuristic(ls.pdf, bsdfPdf(n, v, l, alpha, specularWeight)), 1.0, bounce == maxBounces);
                        let sky = textureSampleLevel(environment, envSampler, l, 0.0).rgb * envIntensity;
                        addLight(&radiance, throughput * brdfSampled(n, v, l, albedo, metallic, alpha, f0) * sky * transmittance *
                                     (NdotL * weight / ls.pdf),
                                 scatters + 1u, indirectClamp);
                    }
                }
            }
            if (emissiveCount > 0u) {
                let es = sample2D(&rs, vertexDim(pathVertex, DIM_EMISSIVE));
                let inv = invertLightCdf(emissiveCount, es.x);
                let e = emissiveAt(inv.index);
                let su = sqrt(inv.remainder);
                let q = e.v0.xyz + e.e1.xyz * (su * (1.0 - es.y)) + e.e2.xyz * (su * es.y);
                let toLight = q - shadingOrigin;
                let dist2 = dot(toLight, toLight);
                let dist = sqrt(dist2);
                let l = toLight / max(dist, 1e-12);
                let cr = cross(e.e1.xyz, e.e2.xyz);
                let facing = select(0.0, -dot(normalize(cr), l), length(cr) > 0.0);
                let cosL = select(facing, abs(facing), e.e1.w > 0.5);
                let NdotL = dot(n, l);
                if (NdotL > 0.0 && dot(ng, l) > 0.0 && cosL > 1e-6 && e.radiance.w > 0.0 && dist > 1e-4) {
                    let lightPdf = lightPdfAt(inv.index) / e.radiance.w * dist2 / cosL;
                    let transmittance = shadowTransmittance(shadingOrigin, l, dist * (1.0 - 1e-4) - 1e-4);
                    if (any(transmittance > vec3f(0.0)) && lightPdf > 0.0) {
                        let weight = select(powerHeuristic(lightPdf, bsdfPdf(n, v, l, alpha, specularWeight)), 1.0, bounce == maxBounces);
                        addLight(&radiance,
                                 throughput * brdfSampled(n, v, l, albedo, metallic, alpha, f0) * e.radiance.rgb * transmittance *
                                     (NdotL * weight / lightPdf),
                                 scatters + 1u, indirectClamp);
                    }
                }
            }
            scatters += 1u;

            let choice = sample2D(&rs, vertexDim(pathVertex, DIM_BSDF));
            let specular = choice.x < specularWeight;
            let dirSample = vec2f(
                min(select((choice.x - specularWeight) / (1.0 - specularWeight), choice.x / specularWeight, specular), ALMOST_ONE),
                choice.y);
            if (!guided && mirror) {
                if (!mirrored) {
                    mirrorAlbedo = clamp(albedo * guideTint, vec3f(0.0), vec3f(1.0));
                    mirrorNormal = n;
                    mirrored = true;
                }
                if (specular) {
                    guideTint *= Fv;
                } else {
                    firstAlbedo = clamp(albedo * guideTint, vec3f(0.0), vec3f(1.0));
                    firstNormal = n;
                    guided = true;
                }
            }
            if (specular) {
                let h = ggxHalfVector(n, alpha, dirSample.x, dirSample.y);
                let l = reflect(-v, h);
                let NdotL = dot(n, l);
                if (NdotL <= 0.0) { break; }
                let NdotV = max(dot(n, v), 1e-4);
                let VdotH = max(dot(v, h), 1e-4);
                let NdotH = max(dot(n, h), 1e-4);
                let F = fresnelSchlick(f0, VdotH);
                let G = smithG1(NdotV, alpha) * smithG1(NdotL, alpha);
                throughput *= F * G * VdotH / (NdotV * NdotH) / specularWeight;
                direction = l;
            } else {
                direction = cosineSample(n, dirSample.x, dirSample.y);
                throughput *= (1.0 - Fv) * (1.0 - metallic) * albedo / (1.0 - specularWeight);
            }
            if (dot(direction, ng) <= 0.0) { break; }
            misBsdfPdf = bsdfPdf(n, v, direction, alpha, specularWeight);
            origin = shadingOrigin;
            misOrigin = shadingOrigin;

            if (bounce >= 2u) {
                let survive = clamp(maxComponent(throughput), 0.05, 0.95);
                if (sample2D(&rs, vertexDim(pathVertex, DIM_ROULETTE)).x > survive) { break; }
                throughput /= survive;
            }
            pathVertex += 1u;
            bounce += 1u;
        }
        if (notFinite(radiance)) { radiance = vec3f(0.0); }
        if (!guided && mirrored) {
            firstAlbedo = mirrorAlbedo;
            firstNormal = mirrorNormal;
        }
        radianceSum += radiance;
        let luminance = dot(radiance, vec3f(0.2126, 0.7152, 0.0722));
        momentSum += luminance * luminance;
        albedoSum += firstAlbedo;
        normalSum += firstNormal;
    }

    let sum = before + vec4f(radianceSum, f32(samplesNow));
    accum[pixel] = sum;
    var albedoBefore = vec4f(0.0);
    var normalBefore = vec4f(0.0);
    if (firstSample != 0u) {
        albedoBefore = aux[pixel];
        normalBefore = aux[pixels + pixel];
    }
    aux[pixel] = albedoBefore + vec4f(albedoSum, f32(samplesNow));
    aux[pixels + pixel] = normalBefore + vec4f(normalSum, f32(samplesNow));
    aux[2u * pixels + pixel] = vec4f(momentBefore + momentSum, 0.0, 0.0, 0.0);
    var color = sum.rgb / max(sum.w, 1.0) * exp2(u.params.y);
    let toneMapping = u32(u.camera.z + 0.5);
    if (toneMapping == 1u) {
        color = toneMapAces(color);
    } else if (toneMapping == 2u) {
        color = toneMapAgx(color);
    } else {
        color = toneMapKhronosPbrNeutral(color);
    }
    color = pow(max(color, vec3f(0.0)), vec3f(1.0 / 2.2));
    // Reduced resolution (a preview): this pixel covers scale x scale of the output.
    let scale = max(u.envSampling.z, 1u);
    let outSize = u.webOffsets2.zw;
    let rowWords = (outSize.x + 63u) / 64u * 64u;  // 256-byte rows (buffer to texture copies)
    let packed = pack4x8unorm(vec4f(color, 1.0));
    for (var dy = 0u; dy < scale; dy++) {
        for (var dx = 0u; dx < scale; dx++) {
            let at = gid * scale + vec2u(dx, dy);
            if (at.x < outSize.x && at.y < outSize.y) {
                atomicStore(&outWords[OUT_FIRST_WORD + at.y * rowWords + at.x], packed);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Denoising (PathTracer::denoise() / denoiseAsync() on WebGPU, where there's
// no Open Image Denoise): an edge-avoiding a-trous wavelet filter (Dammertz
// et al. 2010, with SVGF's variance-guided luminance weights, Schied et al.
// 2017) over the accumulated image, guided by the tracer's first-hit albedo
// and normal. It filters the light that reached each surface (the colour
// divided by its albedo), so textures stay sharp, then multiplies the
// albedo back; each pixel's noise (its samples' variance) sets how far
// light may blend. Bindings of its own (40..45):
//
//   denoisePrepare  accum, aux -> dst: irradiance (rgb), its variance (a)
//   denoiseAtrous   src -> dst, one level (taps dp.step pixels apart)
//   denoiseFinish   src x albedo -> outWords, tone mapped (as pathTrace)
// ---------------------------------------------------------------------------
struct DenoiseParams {
    size: vec2u,      // the traced image's
    step: u32,        // denoiseAtrous: the taps' spacing
    toneMapping: u32,
    exposure: f32,
    scale: u32,       // output pixels per traced pixel (a preview)
    outSize: vec2u,
}

@group(0) @binding(40) var<storage, read> dAccum: array<vec4f>;
@group(0) @binding(41) var<storage, read> dAux: array<vec4f>;
@group(0) @binding(42) var<uniform> dp: DenoiseParams;
@group(0) @binding(43) var<storage, read> dSrc: array<vec4f>;
@group(0) @binding(44) var<storage, read_write> dDst: array<vec4f>;
@group(0) @binding(45) var<storage, read_write> dOut: array<u32>;

const DENOISE_ALBEDO_FLOOR: f32 = 0.002;  // (dark surfaces: their colour isn't divided by ~0)

fn denoiseAlbedo(i: u32) -> vec3f {
    let a = dAux[i];
    return a.rgb / max(a.w, 1.0);
}

fn denoiseNormal(i: u32) -> vec3f {
    let pixels = dp.size.x * dp.size.y;
    let n = dAux[pixels + i];
    let v = n.xyz / max(n.w, 1.0);
    let l = length(v);
    return select(vec3f(0.0), v / l, l > 1e-4);
}

fn luminanceOf(c: vec3f) -> f32 {
    return dot(c, vec3f(0.2126, 0.7152, 0.0722));
}

@compute @workgroup_size(8, 8)
fn denoisePrepare(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= dp.size.x || gid.y >= dp.size.y) { return; }
    let i = gid.y * dp.size.x + gid.x;
    let pixels = dp.size.x * dp.size.y;
    let s = dAccum[i];
    let n = max(s.w, 1.0);
    let color = s.rgb / n;
    let albedo = denoiseAlbedo(i) + vec3f(DENOISE_ALBEDO_FLOOR);
    // The variance of the average's luminance (its samples' over their count),
    // divided like the colour.
    let mean = luminanceOf(color);
    let moment = dAux[2u * pixels + i].x / n;
    let variance = max(moment - mean * mean, 0.0) / n;
    let a = max(luminanceOf(albedo), DENOISE_ALBEDO_FLOOR);
    dDst[i] = vec4f(color / albedo, variance / (a * a));
}

@compute @workgroup_size(8, 8)
fn denoiseAtrous(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= dp.size.x || gid.y >= dp.size.y) { return; }
    let p = vec2i(gid.xy);
    let i = gid.y * dp.size.x + gid.x;
    let centre = dSrc[i];
    let np = denoiseNormal(i);
    let ap = denoiseAlbedo(i);
    let lp = luminanceOf(centre.rgb);
    // The luminance weights' scale: the pixel's noise, a 3 x 3 blur of the
    // variance (SVGF), so a lucky sample doesn't stop the filter.
    var blurred = 0.0;
    var weights = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let q = clamp(p + vec2i(dx, dy), vec2i(0), vec2i(dp.size) - 1);
            let k = select(0.5, 1.0, dx == 0 && dy == 0) * select(0.5, 1.0, dx == 0 || dy == 0);
            blurred += dSrc[u32(q.y) * dp.size.x + u32(q.x)].a * k;
            weights += k;
        }
    }
    let sigmaL = 4.0 * sqrt(max(blurred / weights, 0.0)) + 1e-4;
    var kernel = array<f32, 3>(0.375, 0.25, 0.0625);  // B3 spline, 5 taps (a var: indexed at run time)
    var sum = vec4f(0.0);
    var total = 0.0;
    let stepSize = i32(dp.step);
    for (var ky = -2; ky <= 2; ky++) {
        for (var kx = -2; kx <= 2; kx++) {
            let q = p + vec2i(kx, ky) * stepSize;
            if (q.x < 0 || q.y < 0 || q.x >= i32(dp.size.x) || q.y >= i32(dp.size.y)) { continue; }
            let j = u32(q.y) * dp.size.x + u32(q.x);
            let tap = dSrc[j];
            let nq = denoiseNormal(j);
            // Normals: alike, or both the sky's (none).
            var wn = 1.0;
            if (any(np != vec3f(0.0)) || any(nq != vec3f(0.0))) {
                wn = pow(max(dot(np, nq), 0.0), 64.0);
            }
            let da = ap - denoiseAlbedo(j);
            let wa = exp(-dot(da, da) * 50.0);
            let wl = exp(-abs(lp - luminanceOf(tap.rgb)) / sigmaL);
            let h = kernel[abs(kx)] * kernel[abs(ky)];
            let w = h * wn * wa * wl;
            sum += vec4f(tap.rgb * w, tap.a * w * w);
            total += w;
        }
    }
    if (total <= 0.0) {
        dDst[i] = centre;
        return;
    }
    dDst[i] = vec4f(sum.rgb / total, sum.a / (total * total));
}

@compute @workgroup_size(8, 8)
fn denoiseFinish(@builtin(global_invocation_id) gid: vec3u) {
    if (gid.x >= dp.size.x || gid.y >= dp.size.y) { return; }
    let i = gid.y * dp.size.x + gid.x;
    var color = dSrc[i].rgb * (denoiseAlbedo(i) + vec3f(DENOISE_ALBEDO_FLOOR)) * exp2(dp.exposure);
    if (dp.toneMapping == 1u) {
        color = toneMapAces(color);
    } else if (dp.toneMapping == 2u) {
        color = toneMapAgx(color);
    } else {
        color = toneMapKhronosPbrNeutral(color);
    }
    color = pow(max(color, vec3f(0.0)), vec3f(1.0 / 2.2));
    let packed = pack4x8unorm(vec4f(color, 1.0));
    let rowWords = (dp.outSize.x + 63u) / 64u * 64u;
    for (var dy = 0u; dy < dp.scale; dy++) {
        for (var dx = 0u; dx < dp.scale; dx++) {
            let at = gid.xy * dp.scale + vec2u(dx, dy);
            if (at.x < dp.outSize.x && at.y < dp.outSize.y) { dOut[OUT_FIRST_WORD + at.y * rowWords + at.x] = packed; }
        }
    }
}
