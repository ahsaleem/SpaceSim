from spacesim.app.format import format_distance, format_duration
from spacesim.core.units import AU, DAY


def test_formats():
    assert format_duration(3 * DAY + 4 * 3600 + 12 * 60 + 5) == "3 d 04:12:05"
    assert format_duration(12.5 * 365.25 * DAY) == "12.5 yr"
    assert format_distance(950) == "950 m"
    assert format_distance(3.844e8) == "384,400 km"
    assert format_distance(5.2 * AU) == "5.20 AU"


def test_format_mass_picks_a_friendly_unit():
    from spacesim.app.format import format_mass
    from spacesim.core.units import M_EARTH, M_MOON, M_SUN

    assert format_mass(M_SUN) == "1.00 Msun"
    assert format_mass(M_EARTH) == "1.00 Mearth"
    assert format_mass(M_MOON) == "1.00 Mmoon"
    assert format_mass(420_000.0) == "4.20e+05 kg"
    assert format_mass(0.0) == "0 kg"


def test_format_speed():
    from spacesim.app.format import format_speed

    assert format_speed(7660.0) == "7.66 km/s"
    assert format_speed(12.0) == "12.0 m/s"
