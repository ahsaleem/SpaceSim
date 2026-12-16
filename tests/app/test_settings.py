import pytest

from spacesim.app.settings import SETTINGS_FILE, load_options, save_options
from spacesim.render.lighting import LightMode
from spacesim.render.renderer import RenderOptions


def test_round_trips_every_field(tmp_path):
    path = tmp_path / SETTINGS_FILE
    opts = RenderOptions(
        show_orbits=False,
        show_trails=False,
        min_px=7.5,
        exaggerate=False,
        light_intensity=2.5,
        light_color=(1.0, 0.6, 0.3),
        ambient=0.25,
        light_mode=LightMode.FIXED,
        fixed_direction=(0.0, 1.0, 0.0),
        show_labels=False,
        trail_length=900,
    )
    save_options(opts, path)
    assert load_options(path) == opts


def test_missing_file_gives_defaults(tmp_path):
    assert load_options(tmp_path / "nope.toml") == RenderOptions()


def test_bad_values_fall_back_per_field(tmp_path):
    path = tmp_path / SETTINGS_FILE
    path.write_text(
        'light_intensity = "bright"\nambient = 9\nmin_px = 6.0\nbogus = 1\n'
        'light_mode = "nonsense"\ntrail_length = 100\n',
        encoding="utf-8",
    )
    got = load_options(path)
    default = RenderOptions()
    assert got.light_intensity == default.light_intensity
    assert got.ambient == default.ambient
    assert got.light_mode == default.light_mode
    assert got.min_px == 6.0
    assert got.trail_length == 100


def test_binary_file_gives_defaults(tmp_path):
    path = tmp_path / SETTINGS_FILE
    path.write_bytes(bytes(range(256)) * 4)
    assert load_options(path) == RenderOptions()


def test_unwritable_path_does_not_raise(tmp_path):
    save_options(RenderOptions(), tmp_path)  # a directory, not a file


def test_trail_length_change_replaces_trails_without_dirtying():
    from spacesim.app import panels
    from spacesim.app.state import AppState
    from spacesim.core.scenario import load_scenario
    from spacesim.paths import SCENARIO_DIR
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.trails import Trails

    path = SCENARIO_DIR / "earth_moon.toml"
    state = AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())
    state.take_snapshot()
    old = state.trails
    panels.set_trail_length(state, 123)
    assert state.trails is not old and state.trails.capacity == 123
    assert state.options.trail_length == 123
    assert not state.dirty


def test_fixed_direction_angles_round_trip():
    from spacesim.app import panels

    d = panels.angles_to_direction(*panels.direction_to_angles((0.0, 1.0, 0.0)))
    assert max(abs(a - b) for a, b in zip(d, (0.0, 1.0, 0.0), strict=True)) < 1e-9


def test_parse_intensity_percent_accepts_percent_sign_and_clamps():

    from spacesim.app.settings import parse_intensity_percent as parse

    assert parse("150") == pytest.approx(1.5)
    assert parse(" 200 % ") == pytest.approx(2.0)
    assert parse("1") == pytest.approx(0.3)
    assert parse("9999") == pytest.approx(5.0)


def test_parse_intensity_percent_rejects_garbage():

    from spacesim.app.settings import parse_intensity_percent as parse

    for bad in ("", "bright", "nan", "inf", "%"):
        with pytest.raises(ValueError, match="percentage"):
            parse(bad)


def test_set_trail_length_same_capacity_keeps_trails():
    from spacesim.app import panels
    from spacesim.app.state import AppState
    from spacesim.core.scenario import load_scenario
    from spacesim.paths import SCENARIO_DIR
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.trails import Trails

    path = SCENARIO_DIR / "earth_moon.toml"
    state = AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())
    old = state.trails
    panels.set_trail_length(state, 400)
    assert state.trails is old


@pytest.mark.parametrize("bad, expected", [(0, 10), (-10, 10), (10**9, 5000)])
def test_set_trail_length_clamps_to_range(bad, expected):
    from spacesim.app import panels
    from spacesim.app.state import AppState
    from spacesim.core.scenario import load_scenario
    from spacesim.paths import SCENARIO_DIR
    from spacesim.render.camera import OrbitCamera
    from spacesim.render.trails import Trails

    path = SCENARIO_DIR / "earth_moon.toml"
    state = AppState(load_scenario(path), path, OrbitCamera(), RenderOptions(), Trails())
    panels.set_trail_length(state, bad)
    assert state.options.trail_length == expected
    assert state.trails.capacity == expected


def test_texture_message_persists_until_next_pick_or_selection_change():
    from spacesim.app.panels import remember_texture_message as remember

    assert remember(1, False, "Copy x.png into textures") == "Copy x.png into textures"
    assert remember(1, False, "") == "Copy x.png into textures"  # later frames
    assert remember(1, False, "") == "Copy x.png into textures"
    assert remember(1, True, "") == ""  # the next successful pick clears it
    remember(1, False, "again")
    assert remember(2, False, "") == ""  # selecting another body clears it
