#version 330 core

in vec4 v_color;
in float v_frag_w;

uniform float u_fcoef;

out vec4 f_color;

void main() {
    f_color = v_color;
    gl_FragDepth = log2(v_frag_w) * u_fcoef * 0.5;
}
