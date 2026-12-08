// campello_renderer mesh deformation for app programs, HLSL (DirectX): skins
// and morph targets, as the built-in PBR stages (shaders/directx/default.hlsl)
// and program_deform.glsl / .wgsl / Metal's campello::deform(). In an app
// program's vertex shader, after program_interface.hlsli:
//   #include "campello_renderer/shaders/program_deform.hlsli"
//   uint4  joints  : CAMPELLO_JOINTS;   // in the vertex input struct
//   float4 weights : CAMPELLO_WEIGHTS;
//   CampelloDeformed d = campello_deform(position, normal, float3(0, 0, 0), joints, weights, vertexId);
// with `uint vertexId : SV_VertexID`, and register the program with
// VERTEX_READS including joints and weights: a stage that reads JOINTS_0
// deforms every draw (the renderer binds a one-joint identity palette and no
// morph targets where there's nothing to deform).
//
// Register space 2: the draw's joint palette (column-major float4x4 per
// joint). Space 3: its MorphInfo (target count, whether targets have
// normals, vertex count, up to 8 weights) at t0, POSITION and NORMAL deltas
// at t1 and t2 (target-major, 3 floats per vertex). Raw buffers, as
// default.hlsl reads them.

#define CAMPELLO_JOINTS  TEXCOORD4
#define CAMPELLO_WEIGHTS TEXCOORD5

ByteAddressBuffer campello_jointMatrices : register(t0, space2);
ByteAddressBuffer campello_morphInfo     : register(t0, space3);
ByteAddressBuffer campello_morphPositions : register(t1, space3);
ByteAddressBuffer campello_morphNormals   : register(t2, space3);

/// A vertex after its morph targets and its skin, in the mesh's space.
struct CampelloDeformed {
    float3 position;
    float3 morphed;  ///< The position after the morph targets, before the skin.
    float3 normal;
    float3 tangent;
};

/// Column `c` of joint `joint`'s matrix.
float4 campello_jointColumn(uint joint, uint c) {
    return asfloat(campello_jointMatrices.Load4(joint * 64 + c * 16));
}

/// Morph targets first, then up to 4 joints, per glTF 2.0's order. Weights
/// summing to zero leave the vertex unskinned.
CampelloDeformed campello_deform(float3 position, float3 normal, float3 tangent, uint4 joints, float4 weights,
                                 uint vertexId) {
    uint targets = min(uint(asfloat(campello_morphInfo.Load(0))), 8u);
    bool hasNormal = asfloat(campello_morphInfo.Load(4)) > 0.5;
    uint vertexCount = uint(asfloat(campello_morphInfo.Load(8)));
    for (uint t = 0u; t < targets; ++t) {
        float w = asfloat(campello_morphInfo.Load(12 + t * 4));
        if (w == 0.0) continue;
        uint offset = (t * vertexCount + vertexId) * 12;
        position += w * asfloat(campello_morphPositions.Load3(offset));
        if (hasNormal) normal += w * asfloat(campello_morphNormals.Load3(offset));
    }
    CampelloDeformed d;
    d.morphed = position;
    // The skin as four columns (M * v combines them), identity when unweighted.
    float4 c0 = float4(1, 0, 0, 0), c1 = float4(0, 1, 0, 0), c2 = float4(0, 0, 1, 0), c3 = float4(0, 0, 0, 1);
    if (weights.x + weights.y + weights.z + weights.w > 0.001) {
        c0 = c1 = c2 = c3 = float4(0, 0, 0, 0);
        [unroll] for (int i = 0; i < 4; ++i) {
            if (weights[i] > 0.0) {
                c0 += weights[i] * campello_jointColumn(joints[i], 0);
                c1 += weights[i] * campello_jointColumn(joints[i], 1);
                c2 += weights[i] * campello_jointColumn(joints[i], 2);
                c3 += weights[i] * campello_jointColumn(joints[i], 3);
            }
        }
    }
    d.position = (c0 * position.x + c1 * position.y + c2 * position.z + c3).xyz;
    d.normal = (c0 * normal.x + c1 * normal.y + c2 * normal.z).xyz;
    d.tangent = (c0 * tangent.x + c1 * tangent.y + c2 * tangent.z).xyz;
    return d;
}
