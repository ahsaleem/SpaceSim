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


def _red_pixels(tex) -> int:
    n = tex.size[0]
    px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(n, n, -1)[:, :, :3].astype(int)
    return int(((px[:, :, 0] > 30) & (px[:, :, 0] > 2 * px[:, :, 1] + 10)).sum())


@pytest.mark.gl
def test_belt_rocks_drawn_near_band_drawn_far(ctx):
    from spacesim.render.renderer import Renderer, RenderOptions

    w, earth = _earth_with_belt()
    r = Renderer(ctx)
    opts = RenderOptions(show_orbits=False, show_trails=False)
    near = r.render(w, OrbitCamera(target_id=earth.id, distance=1.2e8, pitch=0.9), 256, 256, opts, None)
    assert _red_pixels(near) > 50
    far = r.render(w, OrbitCamera(target_id=earth.id, distance=1.5e9, pitch=0.9), 256, 256, opts, None)
    assert _red_pixels(far) > 5
    hidden = r.render(
        w, OrbitCamera(target_id=earth.id, distance=1.2e8, pitch=0.9), 256, 256,
        RenderOptions(show_orbits=False, show_trails=False, show_belts=False), None,
    )
    assert _red_pixels(hidden) == 0


@pytest.mark.gl
def test_band_only_skips_rock_maths(ctx, monkeypatch):
    from spacesim.core import belts
    from spacesim.render.renderer import Renderer, RenderOptions

    def boom(*_a, **_k):
        raise AssertionError("belt_positions called for a band-only belt")

    monkeypatch.setattr(belts, "belt_positions", boom)
    w, earth = _earth_with_belt()
    cam = OrbitCamera(target_id=earth.id, distance=1.5e9, pitch=0.9)
    Renderer(ctx).render(w, cam, 128, 128, RenderOptions(), None)


@pytest.mark.gl
def test_rock_buffer_is_reused_across_frames(ctx):
    from spacesim.render.renderer import Renderer, RenderOptions

    w, earth = _earth_with_belt()
    r = Renderer(ctx)
    cam = OrbitCamera(target_id=earth.id, distance=1.2e8)
    r.render(w, cam, 64, 64, RenderOptions(), None)
    vbo = r._rock_vbo
    r.render(w, cam, 64, 64, RenderOptions(), None)
    assert r._rock_vbo is vbo
