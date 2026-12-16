import pytest

from spacesim.core.bodies import Body
from spacesim.core.kepler import OrbitalElements, elements_to_state
from spacesim.core.units import AU, M_EARTH, M_MOON, M_SUN, G
from spacesim.core.world import World


def _add_orbiting(w: World, body: Body, parent_id: int, a: float) -> int:
    parent = w.get(parent_id)
    r, v = elements_to_state(G * (parent.mass + body.mass), OrbitalElements.from_a(a, 0.0))
    body.parent_id = parent_id
    row = w.index_of(parent_id)
    return w.add(body, w.pos[row] + r, w.vel[row] + v)


@pytest.fixture
def sun_earth_moon_iss() -> World:
    w = World()
    sun = w.add(Body("Sun", "star", M_SUN, 6.957e8), [0, 0, 0], [0, 0, 0])
    earth = _add_orbiting(w, Body("Earth", "planet", M_EARTH, 6.371e6), sun, AU)
    _add_orbiting(w, Body("Moon", "moon", M_MOON, 1.7374e6), earth, 3.844e8)
    _add_orbiting(w, Body("ISS", "satellite", 4.2e5, 50.0), earth, 6.778e6)
    return w


@pytest.fixture(scope="session")
def _gl_available() -> bool:
    try:
        import moderngl

        ctx = moderngl.create_standalone_context()
    except Exception:  # noqa: BLE001 - moderngl raises bare Exception when GL is unavailable
        return False
    ctx.release()
    return True


@pytest.fixture(autouse=True)
def _skip_without_gl(request: pytest.FixtureRequest) -> None:
    if request.node.get_closest_marker("gl") and not request.getfixturevalue("_gl_available"):
        pytest.skip("no OpenGL context available")
