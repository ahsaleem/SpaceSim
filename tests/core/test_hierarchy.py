import math

import pytest

from spacesim.core.hierarchy import find_primary, osculating_elements, soi_radius


def ids(w):
    return {b.name: b.id for b in w.bodies}


def test_earth_soi(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    assert soi_radius(w, ids(w)["Earth"]) == pytest.approx(9.24e8, rel=0.02)
    assert soi_radius(w, ids(w)["Sun"]) == math.inf


def test_primaries(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    n = ids(w)
    assert find_primary(w, n["Moon"]) == n["Earth"]  # even though the Sun pulls harder
    assert find_primary(w, n["ISS"]) == n["Earth"]
    assert find_primary(w, n["Earth"]) == n["Sun"]
    assert find_primary(w, n["Sun"]) is None


def test_osculating_elements_of_iss(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    primary, el = osculating_elements(w, ids(w)["ISS"])
    assert primary == ids(w)["Earth"]
    assert el.a == pytest.approx(6.778e6, rel=1e-6) and el.e < 1e-6
