#version 330 core
// Orbit and trail lines. Vertices are already relative to the floating origin (float64 on
// the CPU, then cast), so only the view matrix moves them in the eye's frame.

in vec3 in_pos;
in vec4 in_color;

uniform mat4 u_view;
uniform mat4 u_proj;
uniform float u_fcoef;

out vec4 v_color;
out float v_frag_w;

void main() {
    v_color = in_color;
    gl_Position = u_proj * (u_view * vec4(in_pos, 1.0));
    // Logarithmic depth (near 1 m, far 1e16 m), as in body.vert.
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
