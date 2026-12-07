#version 450
// Test shader program (Vulkan): tint_deform.metal's fragment stage. Reads the
// parameters too (both stages may).
#extension GL_GOOGLE_include_directive : require
#include "campello_renderer/shaders/program_interface.glsl"

CAMPELLO_PROGRAM_PARAMETERS Parameters { vec4 color; } parameters;

layout(location = 0) flat in vec4 color;
layout(location = 0) out vec4 outColor;

void main() {
    outColor = vec4(color.rgb, parameters.color.a);
}
