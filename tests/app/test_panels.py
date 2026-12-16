import math

import pytest

from spacesim.app import panels


def test_parse_elements_accepts_units():
    el = panels.parse_elements(["7000 km", "0.1", "90 deg", "0", "0 deg", "180 deg"])
    assert el.a == pytest.approx(7.0e6) and el.e == 0.1
    assert el.i == pytest.approx(math.pi / 2) and el.nu == pytest.approx(math.pi)


def test_parse_elements_reports_field_on_bad_input():
    with pytest.raises(ValueError, match="^e:"):
        panels.parse_elements(["7000 km", "abc", "0", "0", "0", "0"])
    with pytest.raises(ValueError, match="^a:"):
        panels.parse_elements(["7000 parsecs", "0", "0", "0", "0", "0"])


def test_parse_elements_rejects_inconsistent_orbit():
    with pytest.raises(ValueError, match="inconsistent"):
        panels.parse_elements(["7000 km", "1.5", "0", "0", "0", "0"])
