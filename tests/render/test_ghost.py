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
