// campello_renderer default Vulkan vertex shader — full PBR pipeline.
//
// Vertex slot contract (must match Renderer::VERTEX_SLOT_* constants):
//   location  0  POSITION      vec3   — object-space vertex position
//   location  1  NORMAL        vec3   — object-space vertex normal
//   location  2  TEXCOORD_0    vec2   — primary UV
//   location  3  TANGENT       vec4   — tangent (bitangent sign in .w is unused,
//                                       matching Metal's plain cross(N,T) — see main())
//   location  6  COLOR_0       vec4   — vertex color, (1,1,1,1) fallback
//   location  7  TEXCOORD_1    vec2   — secondary UV, (0,0) fallback
//   location 16  MVP           mat4   — per-node clip-space transform (binding 16,
//                                       locations 16-19)
//   location 24  MODEL         mat4   — per-node world-space transform, same binding
//                                       16 buffer at byte offset 64 (locations 24-27)
//   location 12  INSTANCE      mat4   — EXT_mesh_gpu_instancing: this instance's
//                                       transform (per instance, locations 12-15;
//                                       the identity for other draws)
//
// Only geometric interpolants are output here — material data (MaterialUniforms)
// is read directly by the fragment shader from a UBO (set 0, binding 24), matching
// Metal's architecture (constant MaterialUniforms &mat [[buffer(17)]]) instead of
// being smuggled through vertex attributes as an earlier placeholder version did.
//
// KHR_texture_transform UV math is deliberately NOT done here (unlike that earlier
// placeholder) — it's computed in the fragment shader instead. Affine 2D transforms
// commute with barycentric interpolation (weights always sum to 1), so applying the
// transform before or after interpolation is bit-for-bit equivalent; doing it in the
// fragment stage means MaterialUniforms only needs fragment-stage visibility.
//
// Morph targets and skinning: default_skinned.vert (SKINNED, skinning.glsl), the
// stage the renderer picks for draws with a skin or morph targets.

layout(location = 0) in vec3 position;
layout(location = 1) in vec3 normal;
layout(location = 2) in vec2 texcoord0;
layout(location = 3) in vec4 tangent;
layout(location = 6) in vec4 color0;
layout(location = 7) in vec2 texcoord1;

#include "skinning.glsl"

// A mat4 in a vertex shader input occupies 4 consecutive locations.
layout(location = 16) in mat4 mvp;
layout(location = 24) in mat4 model;
layout(location = 12) in mat4 instanceMatrix;

layout(location = 0) out vec3 worldPos;
layout(location = 1) out vec3 worldNormal;
layout(location = 2) out vec3 worldTangent;
layout(location = 3) out vec3 worldBitangent;
layout(location = 4) out vec2 fragTexcoord0;
layout(location = 5) out vec2 fragTexcoord1;
layout(location = 6) out vec4 fragColor0;

void main() {
    // Renderer::computeNodeTransform()/uploadOneTransform() transpose the source
    // row-major (vector_math) matrices to column-major before upload — the same
    // layout for every backend, Metal included — so the buffer already holds M in
    // the column-major layout GLSL's mat4 expects. A standard column-vector
    // multiply is therefore correct.
    // SKINNED: morphed, then posed by the joints (glTF's order). Then the
    // instance's transform (EXT_mesh_gpu_instancing), as Metal's pbrVertex.
    vec3 morphedPosition = position;
    vec3 morphedNormal = normal;
    applyMorph(morphedPosition, morphedNormal);
    mat4 skin = instanceMatrix * skinMatrix();
    vec4 localPos = skin * vec4(morphedPosition, 1.0);
    vec3 localNormal = (skin * vec4(morphedNormal, 0.0)).xyz;
    vec3 localTangent = (skin * vec4(tangent.xyz, 0.0)).xyz;

    gl_Position   = mvp * localPos;
    // Vulkan's clip-space Y points down; unlike Metal (whose native Y-down NDC
    // is absorbed transparently by drawable presentation), campello_gpu's
    // Vulkan backend does no compensating viewport flip anywhere (no negative-
    // height VkViewport trick), so it has to happen here or the whole frame
    // renders upside down.
    gl_Position.y = -gl_Position.y;

    vec4 worldPos4 = model * localPos;
    worldPos = worldPos4.xyz;

    // No NORMAL (a zero fallback): a zero frame, so the fragment stage uses the flat face normal (glTF).
    vec3 worldN = (model * vec4(localNormal, 0.0)).xyz;
    bool noNormal = dot(worldN, worldN) < 1e-12;
    vec3 N = noNormal ? vec3(0.0) : normalize(worldN);

    // Tangent frame: synthesize an arbitrary tangent orthogonal to N when the
    // mesh has no real TANGENT attribute (near-zero length), otherwise
    // transform the vertex tangent by the model matrix and re-orthogonalize
    // against N (Gram-Schmidt) — mirrors Metal's vertexMain exactly, including
    // not using tangent.w to flip the bitangent sign.
    vec3 T;
    if (length(tangent.xyz) < 0.001) {
        if (abs(N.y) < 0.999) {
            T = normalize(cross(vec3(0.0, 1.0, 0.0), N));
        } else {
            T = normalize(cross(vec3(1.0, 0.0, 0.0), N));
        }
    } else {
        T = normalize((model * vec4(localTangent, 0.0)).xyz);
        T = normalize(T - dot(T, N) * N);
    }
    if (noNormal) T = vec3(0.0);
    vec3 B = cross(N, T);

    worldNormal    = N;
    worldTangent   = T;
    worldBitangent = B;
    fragTexcoord0  = texcoord0;
    fragTexcoord1  = texcoord1;
    fragColor0     = color0;
}
