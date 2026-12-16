#version 330 core
// Additive radial glow. Mode 0: star halo. Mode 1: black-hole ring (placeholder for lensing).

in vec2 v_corner;
in float v_frag_w;

uniform int u_mode;
uniform vec3 u_color;
uniform float u_inner;         // body's displayed radius / quad half-extent
uniform float u_fcoef;

out vec4 f_color;

void main() {
    float r = length(v_corner);
    float k;
    if (u_mode == 0) {
        k = pow(max(1.0 - r, 0.0), 3.0);
    } else {
        float ring = u_inner * 1.5;
        float width = u_inner * 0.35;
        k = exp(-pow((r - ring) / width, 2.0)) * step(r, 1.0);
    }
    f_color = vec4(u_color * k, 1.0);
    gl_FragDepth = log2(v_frag_w) * u_fcoef * 0.5;
}
