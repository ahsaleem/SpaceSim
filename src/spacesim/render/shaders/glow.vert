#version 330 core
// Camera-facing quad around a body centre, built in view space.

in vec2 in_corner;             // [-1, 1]^2

uniform vec3 u_center;         // view space
uniform float u_size;          // half-extent of the quad, metres
uniform mat4 u_proj;
uniform float u_fcoef;

out vec2 v_corner;
out float v_frag_w;

void main() {
    v_corner = in_corner;
    vec4 p = vec4(u_center + vec3(in_corner * u_size, 0.0), 1.0);
    gl_Position = u_proj * p;
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
