"""Body renderer: lit, textured spheres with a floating origin and logarithmic depth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import moderngl
import numpy as np

from spacesim.core.bodies import BodyKind
from spacesim.core.hierarchy import orbit_reference
from spacesim.core.kepler import OrbitalElements, conic_points, state_to_elements
from spacesim.core.prediction import PredictedPath
from spacesim.core.world import World
from spacesim.render.camera import OrbitCamera
from spacesim.render.geometry import display_radius, to_render_space, uv_sphere
from spacesim.render.lighting import MAX_LIGHTS, LightMode, select_lights
from spacesim.render.textures import TextureCache
from spacesim.render.trails import Trails

FAR = 1e16  # must match the camera's far plane
FCOEF = 2.0 / math.log2(FAR + 1.0)
STAR_GLOW_SCALE = 4.0
BLACK_HOLE_RING_SCALE = 3.0
BLACK_HOLE_RING_COLOR = (1.0, 0.55, 0.15)
CLEAR_COLOR = (0.0, 0.0, 0.0, 1.0)
ORBIT_POINTS = 256
ORBIT_ALPHA = 0.5
SELECTED_ORBIT_COLOR = (0.0, 1.0, 1.0, 1.0)
TRAIL_MAX_ALPHA = 0.8
GHOST_COLOR = (1.0, 0.85, 0.2, 0.9)
GHOST_POINTS = 256
LINE_VERTEX_BYTES = 7 * 4  # position (3f) + RGBA (4f)
LINE_INITIAL_VERTICES = 65536
PHASE_COLORS = (  # predicted path, by how many burns came before a segment
    (0.75, 0.75, 0.75, 0.8),
    (1.0, 0.6, 0.15, 0.9),
    (0.25, 0.8, 1.0, 0.9),
    (0.9, 0.35, 0.9, 0.9),
)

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
class Ghost:
    """A draft orbit drawn dashed around its parent while the user edits it."""

    parent_id: int
    elements: OrbitalElements


def dash(points: np.ndarray, closed: bool) -> np.ndarray:
    """Endpoint pairs of every other segment of a polyline, for moderngl.LINES."""
    pts = np.asarray(points)
    nxt = np.roll(pts, -1, axis=0) if closed else pts[1:]
    start = pts[: len(nxt)][::2]
    end = nxt[::2]
    out = np.empty((2 * len(start), pts.shape[1]), dtype=pts.dtype)
    out[0::2] = start
    out[1::2] = end
    return out


@dataclass
class RenderOptions:
    show_orbits: bool = True
    show_trails: bool = True
    min_px: float = 4.0
    exaggerate: bool = True  # if False, min_px is treated as 0
    light_intensity: float = 1.0  # 0.3 - 5.0
    light_color: tuple[float, float, float] = (1.0, 1.0, 1.0)
    ambient: float = 0.04  # 0 - 0.5
    light_mode: LightMode = LightMode.STARS
    fixed_direction: tuple[float, float, float] = (1, 0, 0)
    show_labels: bool = True  # read by the app (Task 12), not by the renderer
    trail_length: int = 400  # read by the app (Task 12), not by the renderer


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
        self._set(self._glow_prog, "u_fcoef", FCOEF)

        self._line_prog = ctx.program(
            vertex_shader=_shader("line.vert"), fragment_shader=_shader("line.frag")
        )
        self._set(self._line_prog, "u_fcoef", FCOEF)
        self._line_capacity = 0
        self._line_vbo: moderngl.Buffer | None = None
        self._line_vao: moderngl.VertexArray | None = None
        self._grow_lines(LINE_INITIAL_VERTICES)

        self._size: tuple[int, int] | None = None
        self._color: moderngl.Texture | None = None
        self._depth: moderngl.Renderbuffer | None = None
        self._fbo: moderngl.Framebuffer | None = None

    @staticmethod
    def _set(prog: moderngl.Program, name: str, value) -> None:
        if name in prog:  # the GLSL compiler drops unused uniforms
            prog[name].value = value

    def _grow_lines(self, vertices: int) -> None:
        """(Re)allocate the shared dynamic line buffer. Only called when it is too small."""
        for obj in (self._line_vao, self._line_vbo):
            if obj is not None:
                obj.release()
        self._line_capacity = vertices
        self._line_vbo = self.ctx.buffer(reserve=vertices * LINE_VERTEX_BYTES, dynamic=True)
        self._line_vao = self.ctx.vertex_array(
            self._line_prog, [(self._line_vbo, "3f 4f", "in_pos", "in_color")]
        )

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
        trails: Trails | None = None,
        ghost: Ghost | None = None,
        prediction: PredictedPath | None = None,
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
                self._draw_world(
                    world, camera, w, h, options, selected_id, trails, ghost, prediction
                )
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
        trails: Trails | None,
        ghost: Ghost | None = None,
        prediction: PredictedPath | None = None,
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

        self._upload_lights(world, origin, camera, view, options)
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
            if body.kind is BodyKind.STAR or body.emits_light:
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

        self._draw_lines(
            world, origin, view, proj, options, selected_id, trails, ghost, prediction
        )
        if glows:
            self._draw_glows(glows, view, proj)

    def _line_vertices(
        self, world, origin, options, selected_id, trails, ghost=None, prediction=None
    ):
        """Build (mode, vertex array) pieces in float64 relative to the origin, then cast."""
        pieces: list[tuple[int, np.ndarray]] = []

        def add(mode: int, pts: np.ndarray, rgba: np.ndarray) -> None:
            v = np.empty((len(pts), 7), dtype=np.float32)
            v[:, :3] = pts  # float64 -> float32 only after the origin was subtracted
            v[:, 3:] = rgba
            pieces.append((mode, v))

        for body in world.bodies:
            parent_pos = None
            if body.parent_id is not None:
                try:
                    parent_pos = world.pos[world.index_of(body.parent_id)] - origin
                except KeyError:
                    pass
            if options.show_orbits:
                ref = orbit_reference(world, body.id)
                if ref is not None:
                    centre_pos, centre_vel, mu, _primary_id = ref
                    row = world.index_of(body.id)
                    el = state_to_elements(mu, world.pos[row] - centre_pos, world.vel[row] - centre_vel)
                    pts = conic_points(el, ORBIT_POINTS)
                    if pts.any():
                        centre = centre_pos - origin
                        rgba = (
                            SELECTED_ORBIT_COLOR
                            if body.id == selected_id
                            else (*body.color, ORBIT_ALPHA)
                        )
                        mode = moderngl.LINE_STRIP if el.is_open else moderngl.LINE_LOOP
                        add(mode, pts + centre, np.asarray(rgba, dtype=np.float32))
            if trails is not None and options.show_trails:
                rel = trails.points(body.id)
                if len(rel) >= 1:
                    base = parent_pos if parent_pos is not None else -origin
                    # Close the trail on the body's current position.
                    pts = np.vstack([rel + base, world.pos[world.index_of(body.id)] - origin])
                    rgba = np.empty((len(pts), 4), dtype=np.float32)
                    rgba[:, :3] = body.color
                    rgba[:, 3] = np.linspace(0.0, TRAIL_MAX_ALPHA, len(pts))
                    add(moderngl.LINE_STRIP, pts, rgba)
        if ghost is not None:
            try:
                centre = world.pos[world.index_of(ghost.parent_id)] - origin
            except KeyError:
                centre = None  # the parent is gone: nothing to draw around
            if centre is not None:
                pts = conic_points(ghost.elements, GHOST_POINTS)
                if pts.any():
                    pairs = dash(pts + centre, closed=not ghost.elements.is_open)
                    add(moderngl.LINES, pairs, np.asarray(GHOST_COLOR, dtype=np.float32))
        if prediction is not None:
            try:
                centre = world.pos[world.index_of(prediction.reference_id)] - origin
            except KeyError:
                centre = None  # the reference body is gone: nothing to draw around
            if centre is not None:
                self._add_prediction(add, prediction, centre)
        return pieces

    @staticmethod
    def _add_prediction(add, prediction: PredictedPath, centre: np.ndarray) -> None:
        """One line strip per segment; a burn's sample sits in both neighbours, so none has a gap."""
        if not prediction.offsets:
            return
        offsets = np.asarray(prediction.offsets, dtype=np.float64)
        segment = np.asarray(prediction.segment)
        for seg in np.unique(segment):
            pts = offsets[segment == seg]
            if len(pts) >= 2:
                rgba = PHASE_COLORS[min(int(seg), len(PHASE_COLORS) - 1)]
                add(moderngl.LINE_STRIP, pts + centre, np.asarray(rgba, dtype=np.float32))

    def _draw_lines(
        self, world, origin, view, proj, options, selected_id, trails, ghost=None, prediction=None
    ) -> None:
        pieces = self._line_vertices(
            world, origin, options, selected_id, trails, ghost, prediction
        )
        if not pieces:
            return
        total = sum(len(v) for _, v in pieces)
        if total > self._line_capacity:
            self._grow_lines(max(total, 2 * self._line_capacity))
        data = np.concatenate([v for _, v in pieces])
        self._line_vbo.orphan()
        self._line_vbo.write(data.tobytes())

        ctx = self.ctx
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        self._fbo.depth_mask = False  # depth-tested, but lines never occlude anything
        prog = self._line_prog
        prog["u_view"].write(to_gl(view))
        prog["u_proj"].write(to_gl(proj))
        first = 0
        for mode, v in pieces:
            self._line_vao.render(mode, vertices=len(v), first=first)
            first += len(v)

    def _upload_lights(
        self, world: World, origin: np.ndarray, camera: OrbitCamera, view: np.ndarray, options
    ) -> None:
        # select_lights works in world space; shift by the floating origin, then into view space.
        lights = select_lights(world, origin, -camera.eye_offset(), options)
        pos = np.zeros((MAX_LIGHTS, 4))
        colors = np.zeros((MAX_LIGHTS, 3))
        for k, light in enumerate(lights):
            if light.position is not None:
                pos[k, :3] = (view @ np.append(light.position - origin, 1.0))[:3]
                pos[k, 3] = 1.0
            else:
                pos[k, :3] = view[:3, :3] @ light.direction
            colors[k] = light.color
        prog = self._body_prog
        if "u_lights" in prog:
            prog["u_lights"].write(pos.astype("f4").tobytes())
        if "u_light_colors" in prog:
            prog["u_light_colors"].write(colors.astype("f4").tobytes())
        self._set(prog, "u_light_count", len(lights))
        self._set(prog, "u_ambient", float(options.ambient))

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
