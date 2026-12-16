from spacesim.app.format import format_distance, format_duration
from spacesim.core.units import AU, DAY


def test_formats():
    assert format_duration(3 * DAY + 4 * 3600 + 12 * 60 + 5) == "3 d 04:12:05"
    assert format_duration(12.5 * 365.25 * DAY) == "12.5 yr"
    assert format_distance(950) == "950 m"
    assert format_distance(3.844e8) == "384,400 km"
    assert format_distance(5.2 * AU) == "5.20 AU"
