#version 330 core

in float v_t;
in float v_frag_w;

uniform vec3 u_color;
uniform float u_alpha;          // band alpha (1 - rock alpha) times 0.35
uniform float u_fcoef;

out vec4 f_color;

void main() {
    f_color = vec4(u_color, u_alpha * sin(3.14159265 * v_t));
    gl_FragDepth = log2(v_frag_w) * u_fcoef * 0.5;
}
