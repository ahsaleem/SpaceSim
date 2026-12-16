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
