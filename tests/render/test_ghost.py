import numpy as np

from spacesim.render.renderer import dash


def test_dash_keeps_every_other_segment():
    pts = np.arange(10 * 3, dtype=float).reshape(10, 3)
    pairs = dash(pts, closed=True)
    assert len(pairs) == 10 and np.array_equal(pairs[0], pts[0]) and np.array_equal(pairs[2], pts[2])
    assert np.array_equal(pairs[1], pts[1])


def test_dash_open_has_no_wraparound_segment():
    pts = np.arange(6 * 3, dtype=float).reshape(6, 3)
    pairs = dash(pts, closed=False)
    assert len(pairs) == 6  # 5 segments -> segments 0, 2, 4
    assert np.array_equal(pairs[-1], pts[5])


def test_ghost_centre_is_parent_or_pair_barycentre():
    from spacesim.core.bodies import Body
    from spacesim.core.kepler import OrbitalElements
    from spacesim.core.world import World
    from spacesim.render.renderer import Ghost, ghost_centre

    w = World()
    a = w.add(Body("A", "star", 3e30, 7e8), [0, 0, 0], [0, 0, 0])
    b = w.add(Body("B", "star", 1e30, 7e8), [4e10, 0, 0], [0, 0, 0])
    el = OrbitalElements.from_a(1e12, 0.0)
    assert np.allclose(ghost_centre(w, Ghost(a, el)), [0, 0, 0])
    assert np.allclose(ghost_centre(w, Ghost(a, el, b)), [1e10, 0, 0])
    w.remove(b)
    assert ghost_centre(w, Ghost(a, el, b)) is None  # the partner is gone: nothing to draw
