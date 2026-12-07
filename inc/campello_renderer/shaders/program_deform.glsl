// campello_renderer mesh deformation for app programs, GLSL (Vulkan): skins
// and morph targets, as the built-in PBR stages (shaders/vulkan/skinning.glsl)
// and Metal's campello::deform(). In an app program's vertex shader, after
// program_interface.glsl:
//   #include "campello_renderer/shaders/program_deform.glsl"
//   layout(location = CAMPELLO_LOCATION_JOINTS)  in uvec4 joints;
//   layout(location = CAMPELLO_LOCATION_WEIGHTS) in vec4 weights;
//   CampelloDeformed d = campello_deform(position, normal, vec3(0.0), joints, weights);
// and register the program with VERTEX_READS including joints and weights:
// a stage that reads JOINTS_0 deforms every draw (the renderer binds a
// one-joint identity palette and no morph targets where there's nothing to
// deform).
//
// Set 2: the draw's joint palette (column-major mat4 per joint). Set 3: its
// MorphInfo (target count, whether targets have normals, vertex count, up to
// 8 weights) at binding 0, POSITION and NORMAL deltas at 1 and 2
// (target-major, 3 floats per vertex).

#define CAMPELLO_LOCATION_JOINTS  4
#define CAMPELLO_LOCATION_WEIGHTS 5

layout(std430, set = 2, binding = 0) readonly buffer CampelloJointMatrices {
    mat4 campello_jointMatrices[];
};
layout(std430, set = 3, binding = 0) readonly buffer CampelloMorphInfo {
    float campello_morphTargetCount;
    float campello_morphHasNormal;
    float campello_morphVertexCount;
    float campello_morphWeights[8];
};
layout(std430, set = 3, binding = 1) readonly buffer CampelloMorphPositions {
    float campello_morphPositions[];
};
layout(std430, set = 3, binding = 2) readonly buffer CampelloMorphNormals {
    float campello_morphNormals[];
};

/// A vertex after its morph targets and its skin, in the mesh's space.
struct CampelloDeformed {
    vec3 position;
    vec3 morphed;  ///< The position after the morph targets, before the skin.
    vec3 normal;
    vec3 tangent;
};

/// Morph targets first, then up to 4 joints, per glTF 2.0's order. Weights
/// summing to zero leave the vertex unskinned.
CampelloDeformed campello_deform(vec3 position, vec3 normal, vec3 tangent, uvec4 joints, vec4 weights) {
    uint targets = min(uint(campello_morphTargetCount), 8u);
    uint vertexCount = uint(campello_morphVertexCount);
    bool hasNormal = campello_morphHasNormal > 0.5;
    uint v = uint(gl_VertexIndex);
    for (uint t = 0u; t < targets; ++t) {
        float w = campello_morphWeights[t];
        if (w == 0.0) continue;
        uint i = (t * vertexCount + v) * 3u;
        position += w * vec3(campello_morphPositions[i], campello_morphPositions[i + 1u], campello_morphPositions[i + 2u]);
        if (hasNormal) {
            normal += w * vec3(campello_morphNormals[i], campello_morphNormals[i + 1u], campello_morphNormals[i + 2u]);
        }
    }
    CampelloDeformed d;
    d.morphed = position;
    mat4 skin = mat4(1.0);
    if (weights.x + weights.y + weights.z + weights.w > 0.001) {
        skin = mat4(0.0);
        for (int i = 0; i < 4; ++i) {
            if (weights[i] > 0.0) skin += weights[i] * campello_jointMatrices[joints[i]];
        }
    }
    d.position = (skin * vec4(position, 1.0)).xyz;
    d.normal = (skin * vec4(normal, 0.0)).xyz;
    d.tangent = (skin * vec4(tangent, 0.0)).xyz;
    return d;
}
