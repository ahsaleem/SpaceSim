import math

import pytest

from spacesim.core.units import AU, DAY, M_SUN, parse_quantity


def test_number_uses_default_unit():
    assert parse_quantity(51.6, "deg") == pytest.approx(math.radians(51.6))
    assert parse_quantity(7, "m") == 7.0


def test_string_with_unit():
    assert parse_quantity("384400 km", "m") == pytest.approx(3.844e8)
    assert parse_quantity("1 AU", "m") == AU
    assert parse_quantity("2 Msun", "kg") == pytest.approx(2 * M_SUN)
    assert parse_quantity("1.5 days", "s") == pytest.approx(1.5 * DAY)
    assert parse_quantity("5.97e24", "kg") == pytest.approx(5.97e24)


def test_unknown_unit_raises():
    with pytest.raises(ValueError, match="unknown unit 'parsec'"):
        parse_quantity("3 parsec", "m")


def test_dimension_mismatch_raises():
    with pytest.raises(ValueError, match="expected length"):
        parse_quantity("5 kg", "m")


def test_velocity_units():
    assert parse_quantity("5 km/s", "km/s") == 5000.0
    assert parse_quantity(2, "km/s") == 2000.0
    assert parse_quantity("7 m/s", "km/s") == 7.0
    with pytest.raises(ValueError):
        parse_quantity("5 km", "km/s")


@pytest.mark.parametrize("text", ["nan h", "inf h", "-inf km", "nan", "1e999 m"])
def test_non_finite_quantities_are_rejected(text):
    unit = "km" if "km" in text or "m" in text else "h"
    with pytest.raises(ValueError, match="finite"):
        parse_quantity(text, unit)
