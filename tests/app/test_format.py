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


def test_warp_label_uses_the_largest_whole_unit():
    from spacesim.app.format import warp_label

    assert warp_label(0.1) == "1 s = 0.1 s"
    assert warp_label(1) == "1 s = 1 s"
    assert warp_label(100) == "1 s = 1.7 min"
    assert warp_label(1e4) == "1 s = 2.8 h"
    assert warp_label(1e5) == "1 s = 1.2 d"
    assert warp_label(1e7) == "1 s = 116 d"


def test_sim_clock_shows_utc_date_with_an_epoch_else_elapsed_time():
    from datetime import UTC, datetime

    from spacesim.app.format import sim_clock

    epoch = datetime(2000, 1, 1, 12, tzinfo=UTC)
    assert sim_clock(epoch, 0.0) == "2000-01-01 12:00:00 UTC"
    assert sim_clock(epoch, 86400.0 + 61.0) == "2000-01-02 12:01:01 UTC"
    assert sim_clock(None, 3 * DAY) == "T+ 3 d 00:00:00"


def test_format_countdown():
    from spacesim.app.format import format_countdown

    assert format_countdown(720) == "T-00:12:00"
    assert format_countdown(-5) == "T+00:00:05"
