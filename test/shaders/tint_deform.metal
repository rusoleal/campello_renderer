// Test shader program: an app program for a loaded asset
// (Renderer::setAssetProgram()). The vertex stage deforms the mesh with
// campello::deform() (skins and morph targets, as the built-in shader) and
// reads a colour from Renderer::setProgramParameters(); the fragment stage
// paints that colour, unlit.
#include "campello_renderer/shaders/program_interface.metal.h"
using namespace metal;

struct VertexIn {
    float3 position [[attribute(CAMPELLO_ATTRIBUTE_POSITION)]];
    float3 normal   [[attribute(CAMPELLO_ATTRIBUTE_NORMAL)]];
    uint4  joints   [[attribute(CAMPELLO_ATTRIBUTE_JOINTS)]];
    float4 weights  [[attribute(CAMPELLO_ATTRIBUTE_WEIGHTS)]];
    CAMPELLO_TRANSFORM_ATTRIBUTES
};

struct Parameters {
    float4 color;
};

struct VertexOut {
    float4 position [[position]];
    float4 color [[flat]];
};

vertex VertexOut vertexMain(VertexIn in [[stage_in]],
                            constant Parameters &parameters [[buffer(CAMPELLO_PROGRAM_PARAMETERS_BUFFER)]],
                            CAMPELLO_DEFORM_PARAMETERS) {
    const campello::Deformed d = CAMPELLO_DEFORM(in.position, in.normal, float3(0.0), in.joints, in.weights);
    VertexOut out;
    out.position = CAMPELLO_MVP(in) * float4(d.position, 1.0);
    out.color = parameters.color;
    return out;
}

fragment float4 fragmentMain(VertexOut in [[stage_in]]) {
    return in.color;
}
