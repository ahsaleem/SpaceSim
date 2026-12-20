#version 330 core
// Planetary ring annulus in the body's equatorial plane. in_ring = (cos, sin, t), t from the inner
// to the outer edge. Axes and centre are in view space (computed in float64 on the CPU).

in vec3 in_ring;

uniform vec3 u_center;          // planet centre, view space
uniform vec3 u_axis_x;
uniform vec3 u_axis_y;
uniform float u_inner;
uniform float u_outer;
uniform mat4 u_proj;
uniform float u_fcoef;

out vec3 v_pos;                 // view space
out float v_t;
out float v_frag_w;

void main() {
    float r = mix(u_inner, u_outer, in_ring.z);
    vec3 p = u_center + (u_axis_x * in_ring.x + u_axis_y * in_ring.y) * r;
    v_pos = p;
    v_t = in_ring.z;
    gl_Position = u_proj * vec4(p, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
