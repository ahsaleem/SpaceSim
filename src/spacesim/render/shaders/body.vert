#version 330 core
// Sphere vertex shader. Everything is in view space: the model-view matrix is built in
// float64 on the CPU (floating origin), so only small, camera-relative values reach float32.

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;

uniform mat4 u_mv;
uniform mat4 u_proj;
uniform float u_fcoef;

out vec3 v_pos;
out vec3 v_normal;
out vec2 v_uv;
out float v_frag_w;

void main() {
    vec4 p = u_mv * vec4(in_pos, 1.0);
    v_pos = p.xyz;
    v_normal = mat3(u_mv) * in_normal;  // rotation + uniform scale; normalised per fragment
    v_uv = in_uv;
    gl_Position = u_proj * p;
    // Logarithmic depth (near 1 m, far 1e16 m).
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
