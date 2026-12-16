import numpy as np
import pytest

moderngl = pytest.importorskip("moderngl")
pytestmark = pytest.mark.gl


@pytest.fixture
def ctx():
    try:
        return moderngl.create_standalone_context(require=330)
    except Exception as exc:  # noqa: BLE001 - moderngl raises bare Exception without GL
        pytest.skip(f"no GL: {exc}")


def test_planet_is_drawn_in_center(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    cam = OrbitCamera(target_id=w.find("Earth").id, distance=3e7)
    tex = Renderer(ctx).render(w, cam, 64, 64, RenderOptions(), None)
    px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(64, 64, -1)
    assert px[32, 32, :3].sum() > 0  # clear colour is black


def test_zero_size_viewport_renders_nothing(ctx):  # Review Focus 2
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    assert Renderer(ctx).render(w, OrbitCamera(target_id=0), 0, 0, RenderOptions(), None) is None


def test_missing_texture_falls_back(ctx, tmp_path):  # Review Focus 3
    from spacesim.render.textures import TextureCache

    assert TextureCache(ctx, [tmp_path]).get("missing.jpg") is None


def test_last_draw_uses_target_as_origin(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    earth = w.find("Earth")
    r = Renderer(ctx)
    r.render(w, OrbitCamera(target_id=earth.id, distance=3e7), 64, 64, RenderOptions(), None)
    centre, radius = r.last_draw[earth.id]
    assert np.allclose(centre, 0.0)
    assert radius == pytest.approx(earth.radius)


def test_render_restores_previous_framebuffer_and_viewport(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    screen = ctx.framebuffer(color_attachments=[ctx.texture((16, 16), 4)])
    screen.use()
    screen.viewport = (1, 2, 5, 6)
    Renderer(ctx).render(w, OrbitCamera(target_id=0), 32, 32, RenderOptions(), None)
    assert ctx.fbo is screen
    assert ctx.viewport == (1, 2, 5, 6)


def test_orbit_lines_and_trails_draw_without_new_buffers(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions
    from spacesim.render.trails import Trails

    sim = load_scenario("scenarios/earth_moon.toml").simulation
    sim.time_warp = 1000.0
    w = sim.world
    trails = Trails()
    for _ in range(50):
        sim.advance(0.016)
        trails.record(w)
    cam = OrbitCamera(target_id=w.find("Earth").id, distance=2e7)
    r = Renderer(ctx)
    bare = RenderOptions(show_orbits=False, show_trails=False)
    off = np.frombuffer(r.render(w, cam, 128, 128, bare, None, trails).read(), np.uint8).copy()
    vbo = r._line_vbo
    on = np.frombuffer(
        r.render(w, cam, 128, 128, RenderOptions(), w.find("ISS").id, trails).read(), np.uint8
    )
    assert r._line_vbo is vbo  # no per-frame allocation
    assert (on != off).any()  # lines changed the image


def test_ghost_draws_and_missing_parent_is_skipped(ctx, sun_earth_moon_iss):
    from spacesim.core.kepler import OrbitalElements
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import GHOST_COLOR, Ghost, Renderer, RenderOptions

    w = sun_earth_moon_iss
    earth = w.find("Earth")
    el = OrbitalElements.from_a(3e7, 0.1)
    cam = OrbitCamera(target_id=earth.id, distance=1e8)
    opts = RenderOptions(show_orbits=False, show_trails=False)
    r = Renderer(ctx)

    def count(ghost):
        tex = r.render(w, cam, 128, 128, opts, None, None, ghost)
        px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(128, 128, -1)[:, :, :3]
        want = np.array(GHOST_COLOR[:3]) * GHOST_COLOR[3] * 255
        return int((np.abs(px.astype(float) - want).max(axis=2) < 40).sum())

    assert count(Ghost(earth.id, el)) > 0
    assert count(Ghost(9999, el)) == 0


def test_intensity_brightens_lit_planet(ctx):
    from spacesim.core.scenario import load_scenario
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    w = load_scenario("scenarios/earth_moon.toml").simulation.world
    cam = OrbitCamera(target_id=w.find("Earth").id, distance=3e7)
    r = Renderer(ctx)

    def centre_sum(intensity: float) -> int:
        tex = r.render(w, cam, 64, 64, RenderOptions(light_intensity=intensity), None)
        px = np.frombuffer(tex.read(), dtype=np.uint8).reshape(64, 64, -1)
        return int(px[32, 32, :3].sum())

    assert centre_sum(3.0) > centre_sum(0.5)
