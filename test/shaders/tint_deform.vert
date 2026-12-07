#version 450
// Test shader program (Vulkan): tint_deform.metal's vertex stage. Deforms the
// mesh with campello_deform() and passes the colour from
// Renderer::setProgramParameters() to the fragment stage.
#extension GL_GOOGLE_include_directive : require
#define CAMPELLO_VERTEX_SHADER
#include "campello_renderer/shaders/program_interface.glsl"
#include "campello_renderer/shaders/program_deform.glsl"

layout(location = CAMPELLO_LOCATION_POSITION) in vec3 position;
layout(location = CAMPELLO_LOCATION_NORMAL)   in vec3 normal;
layout(location = CAMPELLO_LOCATION_JOINTS)   in uvec4 joints;
layout(location = CAMPELLO_LOCATION_WEIGHTS)  in vec4 weights;

CAMPELLO_PROGRAM_PARAMETERS Parameters { vec4 color; } parameters;

layout(location = 0) flat out vec4 color;

void main() {
    CampelloDeformed d = campello_deform(position, normal, vec3(0.0), joints, weights);
    gl_Position = campello_clip(d.position);
    color = parameters.color;
}
