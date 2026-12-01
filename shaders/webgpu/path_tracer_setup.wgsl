// Path tracer setup, WebGPU (PathTracer, path_tracer.hpp): the compute
// kernels of shaders/metal/path_tracer.metal besides pathTrace, ported.
// Each entry point has its own bindings in group 0 (distinct numbers, so the
// module declares them all):
//
//   faceNormals           0..5: each triangle's face normal, its corners'
//                         texture coordinates, normals and its tangent,
//                         into the tracer's triangle buffer (TRI_STRIDE
//                         vec4s per triangle, path_tracer.wgsl).
//   emissiveTriangles     10..13: an emissive instance's triangles in world
//                         space, for the light list.
//   environmentLuminance  20..23: the environment's brightness per texel of a
//                         low resolution cube (the sky's sampling weights).
//
// Mesh buffers are read as words (array<u32>): positions, indices, texture
// coordinates and normals at any 4-byte aligned stride, 16-bit indices and
// 8-bit coordinates unpacked by hand.

const TRI_STRIDE: u32 = 7u;

struct NormalParams {
    triangleCount: u32,
    outOffset: u32,
    indexFormat: u32,   // 0 none, 1 uint16, 2 uint32
    vertexStride: u32,
    uvFormat: u32,      // 0 none, 1 float2, 2 unorm16x2, 3 unorm8x2
    uvStride: u32,
    normalFormat: u32,  // 0 none, 1 float3
    normalStride: u32,
}

@group(0) @binding(0) var<storage, read> nPositions: array<u32>;
@group(0) @binding(1) var<storage, read> nIndices: array<u32>;
@group(0) @binding(2) var<storage, read_write> nOut: array<vec4f>;
@group(0) @binding(3) var<uniform> np: NormalParams;
@group(0) @binding(4) var<storage, read> nTexcoords: array<u32>;
@group(0) @binding(5) var<storage, read> nNormals: array<u32>;

fn nIndex(i: u32) -> u32 {
    if (np.indexFormat == 1u) {
        let word = nIndices[i >> 1u];
        return select(word & 0xffffu, word >> 16u, (i & 1u) == 1u);
    }
    if (np.indexFormat == 2u) { return nIndices[i]; }
    return i;
}

fn nPosition(v: u32) -> vec3f {
    let w = v * np.vertexStride / 4u;
    return vec3f(bitcast<f32>(nPositions[w]), bitcast<f32>(nPositions[w + 1u]), bitcast<f32>(nPositions[w + 2u]));
}

fn texcoordByte(offset: u32) -> u32 {
    return (nTexcoords[offset >> 2u] >> ((offset & 3u) * 8u)) & 0xffu;
}

fn nUV(v: u32) -> vec2f {
    let at = v * np.uvStride;
    if (np.uvFormat == 1u) {
        return vec2f(bitcast<f32>(nTexcoords[at / 4u]), bitcast<f32>(nTexcoords[at / 4u + 1u]));
    }
    if (np.uvFormat == 2u) {
        let word = nTexcoords[at / 4u];
        return vec2f(f32(word & 0xffffu), f32(word >> 16u)) / 65535.0;
    }
    return vec2f(f32(texcoordByte(at)), f32(texcoordByte(at + 1u))) / 255.0;
}

fn nVertexNormal(v: u32) -> vec3f {
    let w = v * np.normalStride / 4u;
    return vec3f(bitcast<f32>(nNormals[w]), bitcast<f32>(nNormals[w + 1u]), bitcast<f32>(nNormals[w + 2u]));
}

@compute @workgroup_size(64)
fn faceNormals(@builtin(global_invocation_id) gid: vec3u) {
    let id = gid.x;
    if (id >= np.triangleCount) { return; }
    var v: array<u32, 3>;
    for (var k = 0u; k < 3u; k++) { v[k] = nIndex(id * 3u + k); }
    let a = nPosition(v[0]);
    let b = nPosition(v[1]);
    let c = nPosition(v[2]);
    let n = cross(b - a, c - a);
    let len = length(n);
    let face = select(vec3f(0.0, 0.0, 1.0), n / len, len > 1e-20);
    let dst = (np.outOffset + id) * TRI_STRIDE;
    nOut[dst] = vec4f(face, 0.0);
    for (var k = 0u; k < 3u; k++) {
        var vn = face;
        if (np.normalFormat == 1u) {
            let vin = nVertexNormal(v[k]);
            let l = length(vin);
            if (l > 1e-12) { vn = vin / l; }
        }
        nOut[dst + 3u + k] = vec4f(vn, 0.0);
    }
    var tangent = vec4f(0.0, 0.0, 0.0, 1.0);
    if (np.uvFormat != 0u) {
        let d1 = nUV(v[1]) - nUV(v[0]);
        let d2 = nUV(v[2]) - nUV(v[0]);
        let r = d1.x * d2.y - d2.x * d1.y;
        if (abs(r) > 1e-20) {
            let e1 = b - a;
            let e2 = c - a;
            let T = (e1 * d2.y - e2 * d1.y) / r;
            let B = (e2 * d1.x - e1 * d2.x) / r;
            if (length(T) > 1e-20) { tangent = vec4f(normalize(T), select(1.0, -1.0, dot(cross(face, T), B) < 0.0)); }
        }
    }
    nOut[dst + 6u] = tangent;
    if (np.uvFormat != 0u) {
        nOut[dst + 1u] = vec4f(nUV(v[0]), nUV(v[1]));
        nOut[dst + 2u] = vec4f(nUV(v[2]), 1.0, 0.0);
    } else {
        nOut[dst + 1u] = vec4f(0.0);
        nOut[dst + 2u] = vec4f(0.0);
    }
}

// ---------------------------------------------------------------------------
struct EmissiveParams {
    triangleCount: u32,
    outOffset: u32,
    indexFormat: u32,
    vertexStride: u32,
    model0: vec4f,
    model1: vec4f,
    model2: vec4f,
    radiance: vec4f,  // rgb; w: 1 when double-sided
}

@group(0) @binding(10) var<storage, read> ePositions: array<u32>;
@group(0) @binding(11) var<storage, read> eIndices: array<u32>;
@group(0) @binding(12) var<storage, read_write> eOut: array<vec4f>;  // 4 per triangle (EmissiveTri)
@group(0) @binding(13) var<uniform> ep: EmissiveParams;

fn eIndex(i: u32) -> u32 {
    if (ep.indexFormat == 1u) {
        let word = eIndices[i >> 1u];
        return select(word & 0xffffu, word >> 16u, (i & 1u) == 1u);
    }
    if (ep.indexFormat == 2u) { return eIndices[i]; }
    return i;
}

@compute @workgroup_size(64)
fn emissiveTriangles(@builtin(global_invocation_id) gid: vec3u) {
    let id = gid.x;
    if (id >= ep.triangleCount) { return; }
    var w: array<vec3f, 3>;
    for (var k = 0u; k < 3u; k++) {
        let at = eIndex(id * 3u + k) * ep.vertexStride / 4u;
        let o = vec4f(bitcast<f32>(ePositions[at]), bitcast<f32>(ePositions[at + 1u]), bitcast<f32>(ePositions[at + 2u]), 1.0);
        w[k] = vec3f(dot(ep.model0, o), dot(ep.model1, o), dot(ep.model2, o));
    }
    var e1 = w[1] - w[0];
    var e2 = w[2] - w[0];
    if (determinant(mat3x3f(ep.model0.xyz, ep.model1.xyz, ep.model2.xyz)) < 0.0) {
        let t = e1;
        e1 = e2;
        e2 = t;
    }
    let dst = (ep.outOffset + id) * 4u;
    eOut[dst] = vec4f(w[0], 0.0);
    eOut[dst + 1u] = vec4f(e1, ep.radiance.w);
    eOut[dst + 2u] = vec4f(e2, 0.0);
    eOut[dst + 3u] = vec4f(ep.radiance.rgb, 0.5 * length(cross(e1, e2)));
}

// ---------------------------------------------------------------------------
struct EnvParams {
    resolution: u32,
    pad0: u32,
    pad1: u32,
    pad2: u32,
}

@group(0) @binding(20) var<storage, read_write> weights: array<f32>;
@group(0) @binding(21) var<uniform> envp: EnvParams;
@group(0) @binding(22) var envCube: texture_cube<f32>;
@group(0) @binding(23) var envCubeSampler: sampler;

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

@compute @workgroup_size(8, 8)
fn environmentLuminance(@builtin(global_invocation_id) gid: vec3u) {
    let R = envp.resolution;
    if (gid.x >= 6u * R || gid.y >= R) { return; }
    let face = gid.x / R;
    let id = (face * R + gid.y) * R + (gid.x - face * R);
    let texel = vec2f(f32(gid.x - face * R), f32(gid.y));
    let lod = max(log2(f32(textureDimensions(envCube).x) / f32(R * 4u)), 0.0);
    var sum = 0.0;
    for (var j = 0u; j < 16u; j++) {
        let uv = (texel + (vec2f(f32(j % 4u), f32(j / 4u)) + 0.5) * 0.25) / f32(R) * 2.0 - 1.0;
        let c = max(textureSampleLevel(envCube, envCubeSampler, normalize(cubeDirection(face, uv)), lod).rgb, vec3f(0.0));
        sum += dot(c, vec3f(0.2126, 0.7152, 0.0722)) / pow(1.0 + dot(uv, uv), 1.5);
    }
    weights[id] = sum / 16.0;
}
