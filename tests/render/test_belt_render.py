import itertools

import numpy as np
import pytest

from spacesim.core.belts import Belt
from spacesim.render.belt_lod import belt_projected_diameter, rock_alpha
from spacesim.render.camera import OrbitCamera


def test_rock_alpha_thresholds():
    assert rock_alpha(600) == 1.0 and rock_alpha(5000) == 1.0
    assert rock_alpha(200) == 0.0 and rock_alpha(0) == 0.0
    assert rock_alpha(400) == pytest.approx(0.5)
    vals = [rock_alpha(s) for s in np.linspace(0, 800, 81)]
    assert all(a <= b for a, b in itertools.pairwise(vals))


def test_projected_diameter_shrinks_with_distance():
    sizes = []
    for dist in (1e8, 1e9, 1e10):
        cam = OrbitCamera(distance=dist)
        sizes.append(belt_projected_diameter(np.zeros(3), 3e7, cam.view(), cam.projection(1.0), 800))
    assert sizes[0] > sizes[1] > sizes[2] > 0


def _earth_with_belt(**kw):
    from spacesim.core.scenario import load_scenario

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    earth = w.find("Earth")
    args = {"name": "B", "parent": earth.id, "inner": 2e7, "outer": 4e7, "count": 4000, "color": (1.0, 0.2, 0.2)}
    args.update(kw)
    w.add_belt(Belt(**args))
    return w, earth


moderngl = pytest.importorskip("moderngl")


@pytest.fixture
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - moderngl raises bare Exception without GL
        pytest.skip(f"no GL: {exc}")


SIZE = 512
OPTS_KW = {"show_orbits": False, "show_trails": False}


def _cam_for_px(world, earth, px):
    """A camera that sees the belt at `px` projected pixels (checked, not assumed)."""
    cam = OrbitCamera(target_id=earth.id, distance=1e8, pitch=0.9)
    belt = world.belts[0]
    proj = cam.projection(1.0)
    cam.distance = belt.outer * proj[1, 1] * SIZE / px
    got = belt_projected_diameter(np.zeros(3), belt.outer, cam.view(), proj, SIZE)
    assert got == pytest.approx(px, rel=1e-6)
    return cam


def _count(tex, channel: int) -> int:
    n = tex.size[0]
    px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(n, n, -1)[:, :, :3].astype(int)
    others = [c for c in range(3) if c != channel]
    return int(((px[:, :, channel] > 30) & (px[:, :, channel] > 2 * px[:, :, others].max(axis=2) + 10)).sum())


def _render_with_positions(ctx, monkeypatch, world, cam, shift=0.0):
    """Render; rock positions are pushed `shift` m away (huge shift = rocks off screen)."""
    from spacesim.core import belts
    from spacesim.render.renderer import Renderer, RenderOptions

    real = belts.belt_positions
    calls = []

    def wrapped(w, b):
        calls.append(b.id)
        return real(w, b) + shift

    monkeypatch.setattr(belts, "belt_positions", wrapped)
    tex = Renderer(ctx).render(world, cam, SIZE, SIZE, RenderOptions(**OPTS_KW), None)
    return tex, calls


@pytest.mark.gl
def test_rocks_drawn_when_near(ctx, monkeypatch):
    w, earth = _earth_with_belt()
    cam = _cam_for_px(w, earth, 700)
    with_rocks, calls = _render_with_positions(ctx, monkeypatch, w, cam)
    assert calls == [0]
    n_rocks = _count(with_rocks, 0)
    off_screen, _ = _render_with_positions(ctx, monkeypatch, w, cam, shift=1e15)
    assert n_rocks > 50
    assert _count(off_screen, 0) == 0  # no band at full rock alpha, so the rocks were the pixels


@pytest.mark.gl
def test_crossfade_draws_rocks_and_band(ctx, monkeypatch):
    w, earth = _earth_with_belt()
    cam = _cam_for_px(w, earth, 400)
    assert 0.0 < rock_alpha(400) < 1.0
    both, calls = _render_with_positions(ctx, monkeypatch, w, cam)
    assert calls == [0]
    band_only, _ = _render_with_positions(ctx, monkeypatch, w, cam, shift=1e15)
    assert _count(band_only, 0) > 0  # the half-alpha band
    assert _count(both, 0) > _count(band_only, 0)  # plus the half-alpha rocks


@pytest.mark.gl
def test_band_drawn_when_far(ctx, monkeypatch):
    w, earth = _earth_with_belt()
    cam = _cam_for_px(w, earth, 100)
    far, calls = _render_with_positions(ctx, monkeypatch, w, cam)
    assert calls == []
    assert _count(far, 0) > 5


@pytest.mark.gl
def test_show_belts_off_draws_nothing(ctx):
    from spacesim.render.renderer import Renderer, RenderOptions

    w, earth = _earth_with_belt()
    cam = _cam_for_px(w, earth, 400)
    tex = Renderer(ctx).render(w, cam, SIZE, SIZE, RenderOptions(show_belts=False, **OPTS_KW), None)
    assert _count(tex, 0) == 0


@pytest.mark.gl
def test_two_belts_share_one_buffer_and_buffer_grows(ctx):
    from spacesim.render.renderer import Renderer, RenderOptions

    w, earth = _earth_with_belt(count=20000)
    w.add_belt(Belt(name="G", parent=earth.id, inner=1e7, outer=3e7, count=20000, color=(0.2, 1.0, 0.2)))
    r = Renderer(ctx)
    start_capacity = r._rock_capacity
    cam = _cam_for_px(w, earth, 700)
    tex = r.render(w, cam, SIZE, SIZE, RenderOptions(**OPTS_KW), None)
    assert r._rock_capacity > start_capacity  # 40k rocks outgrew the first buffer
    assert _count(tex, 0) > 50 and _count(tex, 1) > 50  # both belts drawn from the one VBO
    vbo = r._rock_vbo
    r.render(w, cam, SIZE, SIZE, RenderOptions(**OPTS_KW), None)
    assert r._rock_vbo is vbo  # reused, not reallocated


@pytest.mark.gl
def test_band_only_skips_rock_maths(ctx, monkeypatch):
    from spacesim.core import belts
    from spacesim.render.renderer import Renderer, RenderOptions

    def boom(*_a, **_k):
        raise AssertionError("belt_positions called for a band-only belt")

    monkeypatch.setattr(belts, "belt_positions", boom)
    w, earth = _earth_with_belt()
    cam = _cam_for_px(w, earth, 100)
    Renderer(ctx).render(w, cam, SIZE, SIZE, RenderOptions(), None)
