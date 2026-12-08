// Test shader program, HLSL (DirectX): tint_deform.metal / .vert / .frag.
// Deforms the mesh with campello_deform() and paints the colour from
// Renderer::setProgramParameters(), read by both stages.
#include "campello_renderer/shaders/program_interface.hlsli"
#include "campello_renderer/shaders/program_deform.hlsli"

CAMPELLO_PROGRAM_PARAMETERS(Parameters) { float4 color; };

struct VertexIn {
    float3 position : TEXCOORD0;  // VertexSemantic::position
    float3 normal   : TEXCOORD1;  // VertexSemantic::normal
    uint4  joints   : CAMPELLO_JOINTS;
    float4 weights  : CAMPELLO_WEIGHTS;
    CAMPELLO_TRANSFORM_INPUTS
};

struct VertexOut {
    float4 position : SV_Position;
    nointerpolation float4 color : COLOR0;
};

VertexOut vertexMain(VertexIn input, uint vertexId : SV_VertexID) {
    CampelloDeformed d = campello_deform(input.position, input.normal, float3(0, 0, 0), input.joints, input.weights,
                                         vertexId);
    VertexOut output;
    output.position = CAMPELLO_CLIP(input, d.position);
    output.color = color;
    return output;
}

float4 pixelMain(VertexOut input) : SV_Target {
    return float4(input.color.rgb, color.a);
}
