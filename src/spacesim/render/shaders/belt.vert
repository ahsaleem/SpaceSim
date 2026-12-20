#version 330 core
// Asteroid rocks as lit points. Positions arrive relative to the eye (float64 on the CPU, then
// cast), so only the view rotation is applied here.

in vec3 in_pos;

uniform mat3 u_rot;
uniform mat4 u_proj;
uniform float u_fcoef;
uniform float u_size;           // px, from the belt's projected size (1 at LOD 200 to 3 at 1200)
uniform float u_near_ref;       // metres: rocks closer than this to the eye grow up to 1.5x
uniform vec3 u_color;
uniform float u_alpha;
uniform vec4 u_lights[4];       // view space; w = 1 point light, w = 0 direction toward light
uniform vec3 u_light_colors[4];
uniform int u_light_count;
uniform float u_ambient;

out vec4 v_color;
out float v_frag_w;

void main() {
    vec3 p = u_rot * in_pos;
    float d = max(length(p), 1e-3);
    vec3 V = -p / d;
    float lit = 0.0;
    vec3 light = vec3(0.0);
    for (int i = 0; i < u_light_count; ++i) {
        vec3 L = u_lights[i].w > 0.5 ? normalize(u_lights[i].xyz - p) : normalize(u_lights[i].xyz);
        light += u_light_colors[i] * (0.5 + 0.5 * dot(L, V));  // brighter when we see the lit side
    }
    v_color = vec4(u_color * 1.5 * (vec3(u_ambient + 0.3) + light), u_alpha);  // boosted to read on black
    gl_PointSize = clamp(u_size * clamp(u_near_ref / d, 1.0, 1.5), 1.0, 3.0);
    gl_Position = u_proj * vec4(p, 1.0);
    gl_Position.z = (log2(max(1e-6, 1.0 + gl_Position.w)) * u_fcoef - 1.0) * gl_Position.w;
    v_frag_w = 1.0 + gl_Position.w;
}
