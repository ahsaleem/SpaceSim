#version 330 core
// Annulus of a belt, in the belt's mean plane. in_ring = (cos, sin, t) with t in [0, 1] from the
// inner to the outer edge; u_axis_* are the plane's axes already in view space (float64 on the CPU).

in vec3 in_ring;

uniform vec3 u_center;          // view space
uniform vec3 u_axis_x;
uniform vec3 u_axis_y;
uniform float u_inner;
uniform float u_outer;
uniform mat4 u_proj;
uniform float u_fcoef;

out float v_t;
out float v_frag_w;

void main() {
    float r = mix(u_inner, u_outer, in_ring.z);
    vec3 p = u_center + (u_axis_x * in_ring.x + u_axis_y * in_ring.y) * r;
    v_t = in_ring.z;
    gl_Position = u_proj * vec4(p, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
