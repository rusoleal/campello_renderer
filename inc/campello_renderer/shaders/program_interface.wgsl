// campello_renderer shader program interface, WGSL (WebGPU). In an app
// program's WGSL given to campello_renderer_add_shader_program(WGSL ...):
//   #include "campello_renderer/shaders/program_interface.wgsl"
// (WGSL has no #include: the build expands these lines; a WGSL string given
// to ShaderProgramDesc::wgsl by hand copies what it needs). Entry points
// wgslVertexEntryPoint / wgslFragmentEntryPoint. See
// campello_renderer/program.hpp for the contract; shaders/webgpu/default.wgsl
// follows it.
//
// Vertex attributes: @location(semantic), 0-11 (position 0, normal 1,
// texcoord0 2, tangent 3, color0 6, texcoord1 7, custom0-3 8-11).
//
// Per-draw transforms: WebGPU vertex inputs stop at location 15, so instead
// of the per-instance attributes other backends use (16-19, 24-27) they are
// a storage buffer in group 2, indexed by the instance index (the renderer
// passes each draw's transform index as firstInstance):

struct NodeTransforms {
    mvp: mat4x4f,    // clip from local: clip = mvp * vec4f(position, 1.0)
    model: mat4x4f,  // world from local
}
@group(2) @binding(0) var<storage, read> transforms: array<NodeTransforms>;

// In the vertex entry point:
//   @vertex fn vertexMain(..., @builtin(instance_index) instance: u32) -> ... {
//       let t = transforms[instance];
//       ... t.mvp * vec4f(position, 1.0) ...
//   }
// Groups 0 (material) and 1 (frame: lights, camera, environment) follow
// default.wgsl's declarations. Clip space: Y up, Z in [0, 1] (no flip).

// App data from Renderer::setProgramParameters(): group 2 binding 2, beside
// the transforms, a 256-byte uniform read by both stages (zeros where the
// program has none). Declare your own struct (at most
// Renderer::kProgramParametersMaxSize bytes) and the binding:
//   struct Parameters { color: vec4f, }
//   @group(2) @binding(2) var<uniform> parameters: Parameters;
