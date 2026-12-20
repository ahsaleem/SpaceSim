import numpy as np
import pytest

from spacesim.core.bodies import Rings
from spacesim.render.camera import OrbitCamera
from spacesim.render.lighting import LightMode

moderngl = pytest.importorskip("moderngl")

SIZE = 256
EARTH_R = 6.371e6


@pytest.fixture
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - moderngl raises bare Exception without GL
        pytest.skip(f"no GL: {exc}")


def _world(opacity=1.0):
    from spacesim.core.scenario import load_scenario

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    earth = w.find("Earth")
    earth.rings = Rings(inner=1.3 * EARTH_R, outer=3.0 * EARTH_R, color=(1.0, 1.0, 1.0), opacity=opacity)
    return w, earth


def _opts(**kw):
    from spacesim.render.renderer import RenderOptions

    base = {"show_orbits": False, "show_trails": False, "light_mode": LightMode.FIXED,
            "fixed_direction": (1.0, 0.0, 0.5), "ambient": 0.0}
    base.update(kw)
    return RenderOptions(**base)


def _render(ctx, world, cam, **kw):
    from spacesim.render.renderer import Renderer

    r = Renderer(ctx)
    tex = r.render(world, cam, SIZE, SIZE, _opts(**kw), None)
    assert ctx.error == "GL_NO_ERROR"
    img = np.frombuffer(tex.read(), dtype=np.uint8).reshape(SIZE, SIZE, -1)[::-1, :, :3].astype(int)
    return img  # row 0 at the top


def _pixel(img, cam, point):
    """Image (row, col) of a target-relative world point."""
    clip = cam.projection(1.0) @ cam.view() @ np.append(point, 1.0)
    ndc = clip[:2] / clip[3]
    return int((1 - ndc[1]) * 0.5 * SIZE), int((ndc[0] + 1) * 0.5 * SIZE)


def _top_down(earth, distance=3e7):
    return OrbitCamera(target_id=earth.id, distance=distance, pitch=1.5)


@pytest.mark.gl
def test_ring_visible_around_planet(ctx):
    w, earth = _world()
    cam = _top_down(earth)
    on = _render(ctx, w, cam)
    off = _render(ctx, w, cam, show_rings=False)
    r, c = _pixel(on, cam, [0.0, 2.0 * EARTH_R, 0.0])  # in the ring, clear of the planet
    assert on[r, c].sum() > 60
    assert off[r, c].sum() == 0  # the ring pass is what lit that pixel
    assert (on.sum(axis=2) > 30).sum() > 2 * (off.sum(axis=2) > 30).sum()


@pytest.mark.gl
def test_ring_shadowed_behind_planet(ctx):
    w, earth = _world()
    cam = _top_down(earth)
    img = _render(ctx, w, cam)
    r_in, r_out = 1.3 * EARTH_R, 3.0 * EARTH_R
    rad = r_in + 0.4 * (r_out - r_in)  # same radius for both samples, away from the gap
    shadow = img[_pixel(img, cam, [-rad, 0.0, 0.0])]
    lit = img[_pixel(img, cam, [0.0, rad, 0.0])]
    assert lit.sum() > 60
    assert shadow.sum() < 0.35 * lit.sum()


@pytest.mark.gl
def test_unlit_side_still_faintly_visible(ctx):
    w, earth = _world()
    cam = OrbitCamera(target_id=earth.id, distance=3e7, pitch=-1.5)  # from below, light from above
    img = _render(ctx, w, cam)
    r, c = _pixel(img, cam, [0.0, 2.0 * EARTH_R, 0.0])
    top = _render(ctx, w, _top_down(earth))
    r2, c2 = _pixel(top, _top_down(earth), [0.0, 2.0 * EARTH_R, 0.0])
    assert 0 < img[r, c].sum() < top[r2, c2].sum()


@pytest.mark.gl
def test_zero_opacity_draws_nothing(ctx):
    w, earth = _world(opacity=0.0)
    cam = _top_down(earth)
    assert np.array_equal(_render(ctx, w, cam), _render(ctx, w, cam, show_rings=False))


@pytest.mark.gl
def test_ring_grows_with_exaggerated_planet(ctx):
    w, earth = _world()
    cam = _top_down(earth, distance=4e9)  # planet far under 4 px: min_px inflates it
    centre = SIZE // 2

    def far_pixels(img):
        rr, cc = np.indices(img.shape[:2])
        outside = np.hypot(rr - centre, cc - centre) > 6.5  # beyond the 4 px planet
        return int(((img.sum(axis=2) > 30) & outside).sum())

    assert far_pixels(_render(ctx, w, cam, exaggerate=True)) > 0
    assert far_pixels(_render(ctx, w, cam, exaggerate=False)) == 0


@pytest.mark.gl
@pytest.mark.parametrize("pitch", [0.0, 0.002])
def test_edge_on_ring_no_artifacts(ctx, pitch):
    w, earth = _world()
    cam = OrbitCamera(target_id=earth.id, distance=3e7, yaw=0.0, pitch=pitch)
    img = _render(ctx, w, cam, light_mode=LightMode.FIXED, fixed_direction=(0.3, 0.2, 0.9))
    assert (img >= 0).all()
    planet_px = SIZE * 0.5 * EARTH_R / (3e7 * np.tan(cam.fov_y / 2))
    cols = np.abs(np.arange(SIZE) - SIZE // 2) > planet_px + 3
    lit = img.sum(axis=2) > 30
    assert lit[:, cols].sum(axis=0).max() <= 2  # a sliver, never a filled disc
    if pitch:
        assert lit[:, cols].sum() > 0  # the ring is there, just thin
