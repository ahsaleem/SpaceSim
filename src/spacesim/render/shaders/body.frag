#version 330 core

in vec3 v_pos;
in vec3 v_normal;
in vec2 v_uv;
in float v_frag_w;

uniform sampler2D u_day;
uniform sampler2D u_night;
uniform bool u_has_tex;
uniform bool u_has_night;
uniform vec3 u_color;
uniform int u_mode;            // 0 = lit, 1 = emissive (star), 2 = black hole
uniform vec4 u_lights[4];      // view space; w = 1 point light (star), w = 0 direction
uniform vec3 u_light_colors[4]; // colour x intensity per light
uniform int u_light_count;
uniform float u_ambient;
uniform bool u_selected;
uniform float u_fcoef;

out vec4 f_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(-v_pos);
    vec3 base = u_has_tex ? texture(u_day, v_uv).rgb : u_color;
    vec3 col;
    if (u_mode == 1) {
        col = base;
    } else if (u_mode == 2) {
        col = vec3(0.0);
    } else {
        vec3 diffuse = vec3(0.0);
        float ndl_max = -1.0;
        for (int i = 0; i < u_light_count; ++i) {
            vec3 L = u_lights[i].w > 0.5 ? normalize(u_lights[i].xyz - v_pos)
                                         : normalize(u_lights[i].xyz);
            float ndl = dot(N, L);
            ndl_max = max(ndl_max, ndl);
            diffuse += u_light_colors[i] * max(ndl, 0.0);
        }
        col = base * (vec3(u_ambient) + diffuse);  // no cap: the framebuffer saturates
        if (u_has_night) {
            // == smoothstep(0.0, -0.2, ndl_max); GLSL leaves reversed edges undefined.
            float night = 1.0 - smoothstep(-0.2, 0.0, ndl_max);
            col = mix(col, texture(u_night, v_uv).rgb, night);
        }
    }
    if (u_selected) {
        col += vec3(0.0, 1.0, 1.0) * pow(1.0 - max(dot(N, V), 0.0), 3.0);
    }
    f_color = vec4(col, 1.0);
    gl_FragDepth = log2(v_frag_w) * u_fcoef * 0.5;
}
