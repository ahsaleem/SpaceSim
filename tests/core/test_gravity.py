import numpy as np

from spacesim.core.gravity import accelerations


def test_inverse_square_toward_source():
    pos = np.array([[0.0, 0, 0], [2.0, 0, 0]])
    mu = np.array([8.0, 0.0])
    a = accelerations(pos, mu, np.array([True, False]))
    np.testing.assert_allclose(a[1], [-2.0, 0, 0])  # mu/d^2 = 8/4, toward origin
    np.testing.assert_allclose(a[0], [0, 0, 0])  # test particle does not pull


def test_mutual_attraction_and_no_nan():
    pos = np.array([[0.0, 0, 0], [1.0, 0, 0]])
    mu = np.array([1.0, 3.0])
    a = accelerations(pos, mu, np.array([True, True]))
    assert np.isfinite(a).all()
    np.testing.assert_allclose(a, [[3.0, 0, 0], [-1.0, 0, 0]])
