import numpy as np
import pytest

from spacesim.core.bodies import Body, BodyKind
from spacesim.core.world import World
from spacesim.render.camera import OrbitCamera
from spacesim.render.comet import (
    AU,
    SEGMENTS,
    anti_star_direction,
    tail_fade,
    tail_length,
    tail_ribbons,
)

SUN_MASS = 1.989e30


def _star(w, pos, mass=SUN_MASS, name="Star"):
    return w.add(Body(name, BodyKind.STAR, mass, 7e8, emits_light=True), pos, [0, 0, 0])


def _comet(w, pos, vel=(0.0, 0.0, 0.0)):
    return w.add(Body("C", BodyKind.ASTEROID, 1e12, 5e3, comet=True), pos, vel)


def test_tail_points_away_from_star():
    w = World()
    _star(w, [0, 0, 0])
    c = _comet(w, [0, AU, 0])
    d = anti_star_direction(w, c)
    assert d == pytest.approx([0, 1, 0])
    assert np.linalg.norm(d) == pytest.approx(1.0)


def test_flux_weighting_between_two_stars():
    w = World()
    _star(w, [-1e9, 0, 0], name="A")
    _star(w, [1e12, 0, 0], name="B")
    c = _comet(w, [0, 0, 0])
    d = anti_star_direction(w, c)
    assert d[0] > 0.999  # pushed away from the near star A, along +x


def test_no_star_no_tail():
    w = World()
    w.add(Body("Rock", BodyKind.PLANET, 1e24, 1e6), [AU, 0, 0], [0, 0, 0])  # not an emitter
    c = _comet(w, [0, 0, 0])
    assert anti_star_direction(w, c) is None


def test_tail_zero_beyond_5_au():
    assert tail_length(5.01 * AU) == 0.0
    assert tail_length(4.9 * AU) > 0.0
    assert tail_length(AU) == pytest.approx(0.3 * AU)
    assert tail_length(0.1 * AU) == pytest.approx(0.3 * 0.1 * AU)
    assert tail_length(2 * AU) == pytest.approx(0.6 * AU / 4)  # 0.6 AU is under the 1e11 m cap
    assert tail_length(4 * AU) == pytest.approx(1e11 / 16)  # 1.2 AU would pass it: capped


def test_degenerate_inputs_are_finite():
    w = World()
    _star(w, [0, 0, 0])
    c = _comet(w, [0, 0, 0])  # exactly on the star
    assert anti_star_direction(w, c) is None
    assert tail_length(0.0) == 0.0
    pos = np.array([AU, 0.0, 0.0])
    axis = np.array([1.0, 0.0, 0.0])
    length = tail_length(AU)
    # zero velocity, and the camera eye sitting on the tail axis
    for eye in (pos + axis * 1e9, pos - axis * 1e9, pos):
        ion, dust = tail_ribbons(pos, np.zeros(3), axis, length, eye, 1e8)
        assert ion.shape == dust.shape == (2 * SEGMENTS, 3)
        assert np.isfinite(ion).all() and np.isfinite(dust).all()
    ion, dust = tail_ribbons(pos, np.zeros(3), axis, 0.0, pos, 1e8)  # zero length
    assert np.isfinite(ion).all() and np.isfinite(dust).all()
    fade = tail_fade()
    assert fade.shape == (2 * SEGMENTS,) and fade[0] == 1.0 and fade[-1] == 0.0


def test_ribbons_follow_the_axis_and_dust_bends_back():
    pos = np.zeros(3)
    axis = np.array([1.0, 0.0, 0.0])
    ion, dust = tail_ribbons(pos, [0.0, 10.0, 0.0], axis, 1e9, [0.0, 0.0, 1e10], 1e7)
    tip_ion = ion[-2:].mean(axis=0)
    tip_dust = dust[-2:].mean(axis=0)
    assert tip_ion == pytest.approx([1e9, 0, 0], abs=1.0)
    assert tip_dust[1] < 0.0  # bent against the +y motion


moderngl = pytest.importorskip("moderngl")
SIZE = 256


@pytest.fixture
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - moderngl raises bare Exception without GL
        pytest.skip(f"no GL: {exc}")


def _render(ctx, world, cam, **kw):
    from spacesim.render.renderer import Renderer, RenderOptions

    r = Renderer(ctx)
    opts = RenderOptions(show_orbits=False, show_trails=False, **kw)
    tex = r.render(world, cam, SIZE, SIZE, opts, None)
    assert ctx.error == "GL_NO_ERROR"
    return np.frombuffer(tex.read(), dtype=np.uint8).reshape(SIZE, SIZE, -1)[::-1, :, :3].astype(int)


def _pixel(cam, point):
    clip = cam.projection(1.0) @ cam.view() @ np.append(point, 1.0)
    ndc = clip[:2] / clip[3]
    return int((1 - ndc[1]) * 0.5 * SIZE), int((ndc[0] + 1) * 0.5 * SIZE)


@pytest.mark.gl
def test_comet_tail_drawn(ctx):
    w = World()
    _star(w, [0, 0, 0])
    c = _comet(w, [AU, 0, 0], [0.0, 3e4, 0.0])
    cam = OrbitCamera(target_id=c, distance=1.5e11, pitch=1.5)
    on = _render(ctx, w, cam)
    off = _render(ctx, w, cam, show_tails=False)
    r, col = _pixel(cam, [2.0e10, 0.0, 0.0])  # along the tail, away from the star
    assert on[r, col].sum() > 15
    assert off[r, col].sum() == 0
    cr, cc = _pixel(cam, [0.0, 0.0, 0.0])
    assert off[cr - 1 : cr + 2, cc - 1 : cc + 2].sum() > 0  # the coma stays with tails hidden
    assert on.sum() > off.sum()
