"""Body renderer: lit, textured spheres with a floating origin and logarithmic depth."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib.resources import files

import moderngl
import numpy as np

from spacesim.core import belts as belt_core
from spacesim.core.bodies import BodyKind
from spacesim.core.hierarchy import orbit_reference
from spacesim.core.kepler import OrbitalElements, conic_points, state_to_elements
from spacesim.core.prediction import PredictedPath
from spacesim.core.world import World
from spacesim.render import comet as comet_geo
from spacesim.render.belt_lod import ROCKS_NONE_PX, belt_projected_diameter, rock_alpha
from spacesim.render.camera import OrbitCamera
from spacesim.render.geometry import annulus, display_radius, to_render_space, uv_sphere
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
BAND_ALPHA = 0.35
BAND_SEGMENTS = 128
BAND_RINGS = 8
RING_SEGMENTS = 128
ROCK_PX_FULL = 1200.0  # projected belt size at which rocks reach 3 px (1 px at ROCKS_NONE_PX)
BELT_INITIAL_ROCKS = 20_000
COMA_MIN_PX = 8.0  # coma glow half-extent, pixels, at the least
COMA_SCALE = 3.0
TAIL_WIDTH = 0.03  # ion half-width at the head, as a fraction of the tail length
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
    """A draft orbit drawn dashed around its parent while the user edits it.

    With partner_id it is drawn around the barycentre of the parent and the partner (a body that
    orbits both stars of a binary).
    """

    parent_id: int
    elements: OrbitalElements
    partner_id: int | None = None


def ghost_centre(world: World, ghost: Ghost) -> np.ndarray | None:
    """World position the ghost orbit is drawn around, or None once a body it needs is gone."""
    ids = (ghost.parent_id,) if ghost.partner_id is None else (ghost.parent_id, ghost.partner_id)
    try:
        rows = [world.index_of(i) for i in ids]
    except KeyError:
        return None
    if len(rows) == 1:
        return world.pos[rows[0]].copy()
    masses = np.array([world.bodies[r].mass for r in rows])
    return (world.pos[rows] * masses[:, None]).sum(axis=0) / masses.sum()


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
    show_belts: bool = True
    show_rings: bool = True
    show_tails: bool = True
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

        self._belt_prog = ctx.program(
            vertex_shader=_shader("belt.vert"), fragment_shader=_shader("belt.frag")
        )
        self._band_prog = ctx.program(
            vertex_shader=_shader("band.vert"), fragment_shader=_shader("band.frag")
        )
        self._set(self._belt_prog, "u_fcoef", FCOEF)
        self._set(self._band_prog, "u_fcoef", FCOEF)
        self._band_vbo = ctx.buffer(annulus(BAND_SEGMENTS, BAND_RINGS).tobytes())
        self._band_vao = ctx.vertex_array(self._band_prog, [(self._band_vbo, "3f", "in_ring")])
        self._ring_prog = ctx.program(
            vertex_shader=_shader("ring.vert"), fragment_shader=_shader("ring.frag")
        )
        self._set(self._ring_prog, "u_fcoef", FCOEF)
        self._ring_vbo = ctx.buffer(annulus(RING_SEGMENTS).tobytes())
        self._ring_vao = ctx.vertex_array(self._ring_prog, [(self._ring_vbo, "3f", "in_ring")])
        self._rock_capacity = 0
        self._rock_vbo: moderngl.Buffer | None = None
        self._rock_vao: moderngl.VertexArray | None = None
        self._grow_rocks(BELT_INITIAL_ROCKS)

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

    def _grow_rocks(self, rocks: int) -> None:
        """(Re)allocate the one shared rock buffer; belts are packed into it each frame."""
        for obj in (self._rock_vao, self._rock_vbo):
            if obj is not None:
                obj.release()
        self._rock_capacity = rocks
        self._rock_vbo = self.ctx.buffer(reserve=rocks * 12, dynamic=True)
        self._rock_vao = self.ctx.vertex_array(self._belt_prog, [(self._rock_vbo, "3f", "in_pos")])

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
            elif body.comet:
                px_to_m = 2.0 * float(dist[i]) * math.tan(camera.fov_y / 2.0) / h
                coma = max(r * COMA_SCALE, COMA_MIN_PX * px_to_m)
                glows.append((centre, coma, _GLOW_STAR, comet_geo.DUST_COLOR))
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

        if options.show_belts and world.belts:
            self._draw_belts(world, origin, eye, view, proj, h, options)
        if options.show_rings:
            self._draw_rings(world, centres, radii, view, proj, forward, eye)
        self._draw_lines(
            world, origin, view, proj, options, selected_id, trails, ghost, prediction
        )
        if options.show_tails:
            self._draw_tails(world, origin, eye, view, proj, forward, radii)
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
            centre = ghost_centre(world, ghost)  # None: the parent is gone, nothing to draw around
            if centre is not None:
                centre = centre - origin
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
        for prog in (self._body_prog, self._belt_prog, self._ring_prog):
            if "u_lights" in prog:
                prog["u_lights"].write(pos.astype("f4").tobytes())
            if "u_light_colors" in prog:
                prog["u_light_colors"].write(colors.astype("f4").tobytes())
            self._set(prog, "u_light_count", len(lights))
            self._set(prog, "u_ambient", float(options.ambient))

    def _draw_belts(self, world, origin, eye, view, proj, h, options) -> None:
        """Rocks as lit points when the belt looks big, a translucent band when it looks small.

        Belts that are band-only never reach belt_positions, so far belts cost nothing per rock.
        """
        rot = view[:3, :3]
        drawn: list[tuple[belt_core.Belt, np.ndarray, float, float]] = []  # belt, centre, rock alpha, px
        chunks: list[np.ndarray] = []
        spans: list[tuple[int, int]] = []
        total = 0
        for belt in world.belts:
            try:
                centre, _mu = belt_core.parent_state(world, belt)
            except KeyError:
                continue
            centre = centre - origin
            px = belt_projected_diameter(centre, belt.outer, view, proj, h)
            alpha = rock_alpha(px)
            drawn.append((belt, centre, alpha, px))
            if alpha > 0.0:
                rel = belt_core.belt_positions(world, belt) - (origin + eye)  # float64, eye-relative
                chunks.append(rel.astype(np.float32))
                spans.append((total, len(rel)))
                total += len(rel)
            else:
                spans.append((total, 0))

        ctx = self.ctx
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        if total:
            if total > self._rock_capacity:
                self._grow_rocks(max(total, 2 * self._rock_capacity))
            self._rock_vbo.orphan()
            self._rock_vbo.write(np.concatenate(chunks).tobytes())
            prog = self._belt_prog
            prog["u_rot"].write(to_gl(rot))  # 3x3, column-major
            prog["u_proj"].write(to_gl(proj))
            ctx.enable(moderngl.PROGRAM_POINT_SIZE)
            for (belt, _centre, alpha, px), (first, count) in zip(drawn, spans, strict=True):
                if not count:
                    continue
                t = min(1.0, max(0.0, (px - ROCKS_NONE_PX) / (ROCK_PX_FULL - ROCKS_NONE_PX)))
                self._set(prog, "u_size", 1.0 + 2.0 * t)
                self._set(prog, "u_near_ref", float(belt.outer))
                self._set(prog, "u_color", tuple(float(c) for c in belt.color))
                self._set(prog, "u_alpha", float(alpha))
                self._rock_vao.render(moderngl.POINTS, vertices=count, first=first)

        ctx.disable(moderngl.CULL_FACE)
        self._fbo.depth_mask = False
        prog = self._band_prog
        prog["u_proj"].write(to_gl(proj))
        for belt, centre, alpha, _px in drawn:
            if alpha >= 1.0:
                continue
            c, s = math.cos(belt.tilt), math.sin(belt.tilt)
            axes = rot @ np.array([[1.0, 0.0], [0.0, c], [0.0, s]])  # plane x, y in view space
            centre_view = (view @ np.append(centre, 1.0))[:3]
            self._set(prog, "u_center", tuple(centre_view))
            self._set(prog, "u_axis_x", tuple(axes[:, 0]))
            self._set(prog, "u_axis_y", tuple(axes[:, 1]))
            self._set(prog, "u_inner", float(belt.inner))
            self._set(prog, "u_outer", float(belt.outer))
            self._set(prog, "u_color", tuple(float(x) for x in belt.color))
            self._set(prog, "u_alpha", float((1.0 - alpha) * BAND_ALPHA))
            self._band_vao.render(moderngl.TRIANGLES)

    def _draw_rings(self, world, centres, radii, view, proj, forward, eye) -> None:
        """Banded, lit, translucent rings in each ringed body's equatorial plane.

        Drawn after the opaque bodies, depth-tested without writing, so the planet hides the far
        half of the ring. Ring radii grow with the body's exaggerated radius.
        """
        ringed = [i for i, b in enumerate(world.bodies) if b.rings is not None and radii[i] > 0.0]
        if not ringed:
            return
        ctx = self.ctx
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.DEFAULT_BLENDING
        self._fbo.depth_mask = False
        prog = self._ring_prog
        prog["u_proj"].write(to_gl(proj))
        rot = view[:3, :3]
        for i in ringed:
            body = world.bodies[i]
            rings = body.rings
            scale = float(radii[i]) / body.radius if body.radius > 0 else 1.0
            outer = rings.outer * scale
            if (centres[i] - eye) @ forward < -outer:  # wholly behind the camera
                continue
            pole = np.asarray(body.pole, dtype=np.float64)
            helper = np.array([1.0, 0.0, 0.0]) if abs(pole[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            ax = np.cross(pole, helper)
            ax /= np.linalg.norm(ax)
            ay = np.cross(pole, ax)
            self._set(prog, "u_center", tuple((view @ np.append(centres[i], 1.0))[:3]))
            self._set(prog, "u_axis_x", tuple(rot @ ax))
            self._set(prog, "u_axis_y", tuple(rot @ ay))
            self._set(prog, "u_normal", tuple(rot @ pole))
            self._set(prog, "u_inner", float(rings.inner * scale))
            self._set(prog, "u_outer", float(outer))
            self._set(prog, "u_planet_radius", float(radii[i]))
            self._set(prog, "u_color", rings.color)
            self._set(prog, "u_opacity", float(rings.opacity))
            self._ring_vao.render(moderngl.TRIANGLES)

    def _draw_tails(self, world, origin, eye, view, proj, forward, radii) -> None:
        """Additive ion (blue) and dust (yellow) ribbons, fading to nothing at the tip.

        Built in float64 relative to the floating origin, like the orbit lines, and drawn with the
        line program: depth-tested, no depth write.
        """
        data: list[np.ndarray] = []
        for i, body in enumerate(world.bodies):
            if not body.comet or radii[i] <= 0.0:
                continue
            axis = comet_geo.anti_star_direction(world, body.id)
            r_star = comet_geo.dominant_star_distance(world, body.id)
            if axis is None or r_star is None:
                continue
            length = comet_geo.tail_length(r_star)
            if length <= 0.0:
                continue
            pos = world.pos[i] - origin
            if (pos - eye) @ forward < -length:  # the whole tail is behind the camera
                continue
            ion, dust = comet_geo.tail_ribbons(
                pos, world.vel[i], axis, length, eye, TAIL_WIDTH * length
            )
            fade = comet_geo.tail_fade() * comet_geo.tail_brightness(r_star)
            for strip, color in ((ion, comet_geo.ION_COLOR), (dust, comet_geo.DUST_COLOR)):
                v = np.empty((len(strip), 7), dtype=np.float32)
                v[:, :3] = strip
                v[:, 3:6] = np.asarray(color, dtype=np.float32) * fade[:, None]  # premultiplied
                v[:, 6] = 1.0
                data.append(v)
        if not data:
            return
        total = sum(len(v) for v in data)
        if total > self._line_capacity:
            self._grow_lines(max(total, 2 * self._line_capacity))
        self._line_vbo.orphan()
        self._line_vbo.write(np.concatenate(data).tobytes())

        ctx = self.ctx
        ctx.disable(moderngl.CULL_FACE)
        ctx.enable(moderngl.BLEND)
        ctx.blend_func = moderngl.ADDITIVE_BLENDING
        self._fbo.depth_mask = False
        prog = self._line_prog
        prog["u_view"].write(to_gl(view))
        prog["u_proj"].write(to_gl(proj))
        for k in range(len(data)):
            self._line_vao.render(
                moderngl.TRIANGLE_STRIP, vertices=2 * comet_geo.SEGMENTS, first=k * 2 * comet_geo.SEGMENTS
            )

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
