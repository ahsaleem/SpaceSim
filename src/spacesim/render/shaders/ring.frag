#version 330 core

in vec3 v_pos;
in float v_t;
in float v_frag_w;

uniform vec3 u_center;
uniform vec3 u_normal;          // ring-plane normal (the pole), view space
uniform float u_planet_radius;  // drawn radius, matches the ring scale
uniform vec3 u_color;
uniform float u_opacity;
uniform vec4 u_lights[4];       // view space; w = 1 point light, w = 0 direction
uniform vec3 u_light_colors[4];
uniform int u_light_count;
uniform float u_ambient;
uniform float u_fcoef;

out vec4 f_color;

const float TRANSMISSION = 0.35;  // share of light that shows through from the far side

void main() {
    float t = v_t;
    // Radial banding: 0.6 + 0.4 * sin at a few frequencies, and a dark Cassini-like gap.
    float bands = 0.6 + 0.4 * (0.5 * sin(t * 38.0) + 0.3 * sin(t * 97.0 + 1.3) + 0.2 * sin(t * 211.0 + 0.4));
    float gap = 1.0 - 0.95 * (1.0 - smoothstep(0.0, 0.025, abs(t - 0.7)));
    float edge = smoothstep(0.0, 0.03, t) * (1.0 - smoothstep(0.97, 1.0, t));
    float alpha = u_opacity * gap * edge * (0.55 + 0.45 * bands);

    vec3 N = normalize(u_normal);
    vec3 V = normalize(-v_pos);
    vec3 rel = v_pos - u_center;    // fragment relative to the planet, small and float32-safe
    float side = dot(N, V) >= 0.0 ? 1.0 : -1.0;  // which face of the ring the camera sees

    vec3 lit = vec3(u_ambient);
    for (int i = 0; i < u_light_count; ++i) {
        vec3 L = u_lights[i].w > 0.5 ? normalize(u_lights[i].xyz - v_pos) : normalize(u_lights[i].xyz);
        float ndl = dot(N, L);
        // Same side as the viewer: reflected light. Opposite side: faint diffuse transmission.
        float k = (ndl * side > 0.0) ? abs(ndl) : TRANSMISSION * abs(ndl);
        // Planet shadow: does the ray toward the light pass through the planet's sphere?
        float b = dot(rel, L);
        float d = sqrt(max(dot(rel, rel) - b * b, 0.0));  // miss distance of that ray
        float shadow = b < 0.0 ? 1.0 - smoothstep(0.97 * u_planet_radius, 1.03 * u_planet_radius, d) : 0.0;
        lit += u_light_colors[i] * k * (1.0 - shadow);
    }
    f_color = vec4(u_color * bands * lit, alpha);
    gl_FragDepth = log2(v_frag_w) * u_fcoef * 0.5;
}
