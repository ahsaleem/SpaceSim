from pathlib import Path

import pytest

pytestmark = pytest.mark.gl

SCENARIO = Path(__file__).resolve().parents[2] / "scenarios" / "earth_moon.toml"


def test_app_runs_a_few_frames():
    from spacesim.app.main import main

    assert main([str(SCENARIO), "--frames", "5"]) == 0
