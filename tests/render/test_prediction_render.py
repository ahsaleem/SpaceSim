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


def _world_and_path():
    from spacesim.core.bodies import Body
    from spacesim.core.prediction import PredictedPath
    from spacesim.core.world import World

    w = World()
    earth = w.add(Body("Earth", "planet", 5.97e24, 1e5), [0, 0, 0], [0, 0, 0])
    # two horizontal segments, one above the planet and one below it; no apex in between
    path = PredictedPath(craft_id=99, reference_id=earth)
    for seg, y in ((0, 2.0e6), (1, -2.0e6)):
        for x in np.linspace(-4e6, 4e6, 20):
            path.times.append(0.0)
            path.offsets.append(np.array([x, y, 0.0]))
            path.segment.append(seg)
    return w, earth, path


def _render(ctx, w, earth, path):
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.renderer import Renderer, RenderOptions

    cam = OrbitCamera(target_id=earth, distance=2.5e7, yaw=0.0, pitch=1.5)
    opts = RenderOptions(show_orbits=False, show_trails=False)
    tex = Renderer(ctx).render(w, cam, 128, 128, opts, None, prediction=path)
    return np.frombuffer(tex.read(), dtype=np.uint8).reshape(128, 128, -1)[..., :3] / 255.0


def _count(px, rgba):
    # lines are alpha-blended onto black, so compare against colour * alpha
    want = np.array(rgba[:3]) * rgba[3]
    return int((np.abs(px - want).max(axis=2) < 0.1).sum())


def test_prediction_drawn_in_phase_colours(ctx):
    from spacesim.render.renderer import PHASE_COLORS

    w, earth, path = _world_and_path()
    px = _render(ctx, w, earth, path)
    assert _count(px, PHASE_COLORS[0]) > 20
    assert _count(px, PHASE_COLORS[1]) > 20


def test_prediction_not_drawn_when_reference_is_gone(ctx):
    from spacesim.render.renderer import PHASE_COLORS

    w, earth, path = _world_and_path()
    path.reference_id = 10**9
    px = _render(ctx, w, earth, path)
    assert _count(px, PHASE_COLORS[1]) == 0  # (the grey of [0] can match the planet)
