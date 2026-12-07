// campello_renderer mesh deformation for app programs, WGSL (WebGPU): skins
// and morph targets, as the built-in vs_skinned and Metal's
// campello::deform(). In an app program's WGSL:
//   #include "campello_renderer/shaders/program_deform.wgsl"
//   @vertex fn vertexMain(@location(0) position: vec3f, @location(1) normal: vec3f,
//                         @location(4) joints: vec4u, @location(5) weights: vec4f,
//                         @builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) ... {
//       let d = campello_deform(position, normal, vec3f(0.0), joints, weights, vertex);
// and register the program with VERTEX_READS including joints and weights:
// a stage that reads JOINTS_0 deforms every draw (the renderer binds a
// one-joint identity palette and no morph targets where there's nothing to
// deform).
//
// Group 3: the draw's joint palette (binding 0), its MorphInfo (1), its
// POSITION and NORMAL deltas (2, 3; target-major, 3 floats per vertex).

struct CampelloMorphInfo {
    targetCount: f32,
    hasNormal: f32,
    vertexCount: f32,
    weights: array<f32, 8>,
}
@group(3) @binding(0) var<storage, read> campello_jointMatrices: array<mat4x4f>;
@group(3) @binding(1) var<storage, read> campello_morphInfo: CampelloMorphInfo;
@group(3) @binding(2) var<storage, read> campello_morphPositions: array<f32>;
@group(3) @binding(3) var<storage, read> campello_morphNormals: array<f32>;

// A vertex after its morph targets and its skin, in the mesh's space.
struct CampelloDeformed {
    position: vec3f,
    morphed: vec3f,  // the position after the morph targets, before the skin
    normal: vec3f,
    tangent: vec3f,
}

// Morph targets first, then up to 4 joints, per glTF 2.0's order. Weights
// summing to zero leave the vertex unskinned.
fn campello_deform(position_in: vec3f, normal_in: vec3f, tangent: vec3f, joints: vec4u, weights: vec4f,
                   vertex: u32) -> CampelloDeformed {
    var position = position_in;
    var normal = normal_in;
    let targets = min(u32(campello_morphInfo.targetCount), 8u);
    let vertexCount = u32(campello_morphInfo.vertexCount);
    let hasNormal = campello_morphInfo.hasNormal > 0.5;
    for (var t = 0u; t < targets; t++) {
        let w = campello_morphInfo.weights[t];
        if (w == 0.0) { continue; }
        let i = (t * vertexCount + vertex) * 3u;
        position += w * vec3f(campello_morphPositions[i], campello_morphPositions[i + 1u], campello_morphPositions[i + 2u]);
        if (hasNormal) {
            normal += w * vec3f(campello_morphNormals[i], campello_morphNormals[i + 1u], campello_morphNormals[i + 2u]);
        }
    }
    var skin = mat4x4f(vec4f(1.0, 0.0, 0.0, 0.0), vec4f(0.0, 1.0, 0.0, 0.0),
                       vec4f(0.0, 0.0, 1.0, 0.0), vec4f(0.0, 0.0, 0.0, 1.0));
    if (weights.x + weights.y + weights.z + weights.w > 0.001) {
        let count = arrayLength(&campello_jointMatrices);
        skin = mat4x4f(vec4f(0.0), vec4f(0.0), vec4f(0.0), vec4f(0.0));
        for (var i = 0u; i < 4u; i++) {
            if (weights[i] > 0.0 && joints[i] < count) {
                skin += weights[i] * campello_jointMatrices[joints[i]];
            }
        }
    }
    var d: CampelloDeformed;
    d.morphed = position;
    d.position = (skin * vec4f(position, 1.0)).xyz;
    d.normal = (skin * vec4f(normal, 0.0)).xyz;
    d.tangent = (skin * vec4f(tangent, 0.0)).xyz;
    return d;
}
