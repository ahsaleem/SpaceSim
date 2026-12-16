from spacesim.cli import main


def test_run_earth_moon(capsys):
    assert main(["run", "scenarios/earth_moon.toml", "--days", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "Lunar Orbiter" in out and "Moon" in out and "energy drift:" in out


def test_missing_file_returns_2(capsys):
    assert main(["run", "nope.toml"]) == 2
    assert "error:" in capsys.readouterr().err


def test_run_leo_to_geo_does_not_hang_and_counts_burns(capsys):
    # start_paused = true and pause_before_burn must not stall a headless run
    assert main(["run", "scenarios/leo_to_geo.toml", "--days", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "collisions: 0" in out and "burns: 2" in out


def test_run_ignores_pause_before_burn(tmp_path, capsys):
    from spacesim.core.scenario import dumps_scenario, load_scenario

    sc = load_scenario("scenarios/leo_to_geo.toml")
    sc.simulation.pause_before_burn = True
    sc.simulation.paused = False
    path = tmp_path / "s.toml"
    path.write_text(dumps_scenario(sc), encoding="utf-8")
    assert main(["run", str(path), "--days", "0.5"]) == 0
    assert "burns: 2" in capsys.readouterr().out
