// Test shader program (WebGPU): tint_deform.metal. The vertex stage deforms
// the mesh with campello_deform() and reads a colour from
// Renderer::setProgramParameters(); the fragment stage paints it, unlit (and
// reads the parameters too: both stages may).
#include "campello_renderer/shaders/program_interface.wgsl"
#include "campello_renderer/shaders/program_deform.wgsl"

struct Parameters {
    color: vec4f,
}
@group(2) @binding(2) var<uniform> parameters: Parameters;

struct VertexOut {
    @builtin(position) position: vec4f,
    @location(0) @interpolate(flat) color: vec4f,
}

@vertex
fn vertexMain(@location(0) position: vec3f, @location(1) normal: vec3f,
              @location(4) joints: vec4u, @location(5) weights: vec4f,
              @builtin(vertex_index) vertex: u32, @builtin(instance_index) instance: u32) -> VertexOut {
    let d = campello_deform(position, normal, vec3f(0.0), joints, weights, vertex);
    var out: VertexOut;
    out.position = transforms[instance].mvp * vec4f(d.position, 1.0);
    out.color = parameters.color;
    return out;
}

@fragment
fn fragmentMain(in: VertexOut) -> @location(0) vec4f {
    return vec4f(in.color.rgb, parameters.color.a);
}
