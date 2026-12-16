"""Body renderer: lit, textured spheres with a floating origin and logarithmic depth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import moderngl
import numpy as np

from spacesim.core.bodies import BodyKind
from spacesim.core.world import World
from spacesim.render.camera import OrbitCamera
from spacesim.render.geometry import display_radius, to_render_space, uv_sphere
from spacesim.render.textures import TextureCache

FAR = 1e16  # must match the camera's far plane
FCOEF = 2.0 / math.log2(FAR + 1.0)
AMBIENT = 0.04
MAX_LIGHTS = 4
STAR_GLOW_SCALE = 4.0
BLACK_HOLE_RING_SCALE = 3.0
BLACK_HOLE_RING_COLOR = (1.0, 0.55, 0.15)
CLEAR_COLOR = (0.0, 0.0, 0.0, 1.0)

_MODE_LIT, _MODE_EMISSIVE, _MODE_BLACK_HOLE = 0, 1, 2
_GLOW_STAR, _GLOW_RING = 0, 1


def to_gl(m: np.ndarray) -> bytes:
    """Row-major float64 matrix to column-major float32 bytes for a GLSL mat4 uniform."""
    return np.asarray(m).T.astype("f4").tobytes()


def _shader(name: str) -> str:
    return (files("spacesim.render") / "shaders" / name).read_text(encoding="utf-8")


def model_matrix(centre: np.ndarray, angle: float, radius: float) -> np.ndarray:
    """translate(centre) . rotate_z(angle) . scale(radius), row-major float64."""
    c, s = math.cos(angle), math.sin(angle)
    m = np.eye(4)
    m[:3, :3] = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]) * radius
    m[:3, 3] = centre
    return m


@dataclass
class RenderOptions:
    show_orbits: bool = True
    show_trails: bool = True
    min_px: float = 4.0
    exaggerate: bool = True  # if False, min_px is treated as 0


class Renderer:
    def __init__(self, ctx: moderngl.Context) -> None:
        self.ctx = ctx
        self.textures = TextureCache(ctx)
        self.last_draw: dict[int, tuple[np.ndarray, float]] = {}

        self._body_prog = ctx.program(
            vertex_shader=_shader("body.vert"), fragment_shader=_shader("body.frag")
        )
        self._glow_prog = ctx.program(
            vertex_shader=_shader("glow.vert"), fragment_shader=_shader("glow.frag")
        )
        verts, idx = uv_sphere()
        self._sphere_vbo = ctx.buffer(verts.tobytes())
        self._sphere_ibo = ctx.buffer(idx.tobytes())
        self._sphere = ctx.vertex_array(
            self._body_prog,
            [(self._sphere_vbo, "3f 3f 2f", "in_pos", "in_normal", "in_uv")],
            self._sphere_ibo,
            index_element_size=4,
        )
        corners = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1]], dtype="f4")
        self._quad_vbo = ctx.buffer(corners.tobytes())
        self._quad = ctx.vertex_array(self._glow_prog, [(self._quad_vbo, "2f", "in_corner")])

        self._set(self._body_prog, "u_day", 0)
        self._set(self._body_prog, "u_night", 1)
        self._set(self._body_prog, "u_fcoef", FCOEF)
        self._set(self._body_prog, "u_ambient", AMBIENT)
        self._set(self._glow_prog, "u_fcoef", FCOEF)

        self._size: tuple[int, int] | None = None
        self._color: moderngl.Texture | None = None
        self._depth: moderngl.Renderbuffer | None = None
        self._fbo: moderngl.Framebuffer | None = None

    @staticmethod
    def _set(prog: moderngl.Program, name: str, value) -> None:
        if name in prog:  # the GLSL compiler drops unused uniforms
            prog[name].value = value

    def _ensure_target(self, w: int, h: int) -> None:
        if self._size == (w, h):
            return
        for obj in (self._fbo, self._color, self._depth):
            if obj is not None:
                obj.release()
        self._color = self.ctx.texture((w, h), 4)
        self._color.filter = (moderngl.LINEAR, moderngl.LINEAR)
        self._depth = self.ctx.depth_renderbuffer((w, h))
        self._fbo = self.ctx.framebuffer(
            color_attachments=[self._color], depth_attachment=self._depth
        )
        self._size = (w, h)

    def render(
        self,
        world: World,
        camera: OrbitCamera,
        w: int,
        h: int,
        options: RenderOptions,
        selected_id: int | None,
    ) -> moderngl.Texture | None:
        if w < 1 or h < 1:
            return None
        self._ensure_target(w, h)
        self.last_draw = {}

        # The scope rebinds the previous framebuffer (with its viewport) and enable flags on
        # exit, so ImGui finds the context as it left it.
        with self.ctx.scope(self._fbo, enable_only=moderngl.DEPTH_TEST | moderngl.CULL_FACE):
            self._fbo.depth_mask = True
            self._fbo.clear(*CLEAR_COLOR, depth=1.0)
            if len(world):
                self._draw_world(world, camera, w, h, options, selected_id)
            self.ctx.blend_func = moderngl.DEFAULT_BLENDING
        return self._color

    def _draw_world(
        self,
        world: World,
        camera: OrbitCamera,
        w: int,
        h: int,
        options: RenderOptions,
        selected_id: int | None,
    ) -> None:
        origin = np.zeros(3)
        if camera.target_id is not None:
            try:
                origin = world.pos[world.index_of(camera.target_id)]
            except KeyError:
                pass
        centres = to_render_space(world.pos, origin).astype(np.float64)
        eye = camera.eye_offset()
        dist = np.linalg.norm(centres - eye, axis=1)
        min_px = options.min_px if options.exaggerate else 0.0
        radii = display_radius(world.radius, dist, camera.fov_y, h, min_px)

        view = camera.view()
        proj = camera.projection(w / h)
        forward = -view[2, :3]

        self._upload_lights(world, centres, view)
        prog = self._body_prog
        prog["u_proj"].write(to_gl(proj))

        glows: list[tuple[np.ndarray, float, int, tuple[float, float, float]]] = []
        for i, body in enumerate(world.bodies):
            r = float(radii[i])
            centre = centres[i]
            if r <= 0.0 or (centre - eye) @ forward < -r:  # nothing to draw, or behind us
                continue
            self.last_draw[body.id] = (centre.copy(), r)

            angle = 0.0
            if body.rotation_period > 0:
                angle = 2.0 * math.pi * ((world.time / body.rotation_period) % 1.0)
            mv = view @ model_matrix(centre, angle, r)
            prog["u_mv"].write(to_gl(mv))

            mode = _MODE_LIT
            if body.kind is BodyKind.STAR:
                mode = _MODE_EMISSIVE
                glows.append((centre, r * STAR_GLOW_SCALE, _GLOW_STAR, body.color))
            elif body.kind is BodyKind.BLACK_HOLE:
                mode = _MODE_BLACK_HOLE
                glows.append((centre, r * BLACK_HOLE_RING_SCALE, _GLOW_RING, BLACK_HOLE_RING_COLOR))
            self._set(prog, "u_mode", mode)

            day = None if mode == _MODE_BLACK_HOLE else self.textures.get(body.texture)
            self._set(prog, "u_has_tex", day is not None)
            if day is not None:
                day.use(0)
            night = (
                self.textures.get("earth_night.jpg") if body.texture == "earth_day.jpg" else None
            )
            self._set(prog, "u_has_night", night is not None)
            if night is not None:
                night.use(1)
            self._set(prog, "u_color", tuple(float(c) for c in body.color))
            self._set(prog, "u_selected", body.id == selected_id)
            self._sphere.render(moderngl.TRIANGLES)

        if glows:
            self._draw_glows(glows, view, proj)

    def _upload_lights(self, world: World, centres: np.ndarray, view: np.ndarray) -> None:
        stars = [i for i, b in enumerate(world.bodies) if b.kind is BodyKind.STAR][:MAX_LIGHTS]
        lights = np.zeros((MAX_LIGHTS, 4))
        if stars:
            for k, i in enumerate(stars):
                lights[k, :3] = (view @ np.append(centres[i], 1.0))[:3]
                lights[k, 3] = 1.0
            count = len(stars)
        else:  # no star: a default directional light from +x
            lights[0, :3] = view[:3, :3] @ np.array([1.0, 0.0, 0.0])
            count = 1
        prog = self._body_prog
        if "u_lights" in prog:
            prog["u_lights"].write(lights.astype("f4").tobytes())
        self._set(prog, "u_light_count", count)

    def _draw_glows(self, glows, view: np.ndarray, proj: np.ndarray) -> None:
        ctx = self.ctx
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ADDITIVE_BLENDING
        self._fbo.depth_mask = False
        prog = self._glow_prog
        prog["u_proj"].write(to_gl(proj))
        self._set(prog, "u_inner", 1.0 / BLACK_HOLE_RING_SCALE)  # ring mode only
        for centre, size, mode, color in glows:
            self._set(prog, "u_center", tuple((view @ np.append(centre, 1.0))[:3]))
            self._set(prog, "u_size", float(size))
            self._set(prog, "u_mode", mode)
            self._set(prog, "u_color", tuple(float(c) for c in color))
            self._quad.render(moderngl.TRIANGLE_STRIP)
