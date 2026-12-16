import pytest

pytestmark = pytest.mark.gl


def test_app_runs_a_few_frames():
    from spacesim.app.main import main

    assert main(["scenarios/earth_moon.toml", "--frames", "5"]) == 0
