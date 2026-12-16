from spacesim.cli import main


def test_run_earth_moon(capsys):
    assert main(["run", "scenarios/earth_moon.toml", "--days", "0.5"]) == 0
    out = capsys.readouterr().out
    assert "Lunar Orbiter" in out and "Moon" in out and "energy drift:" in out


def test_missing_file_returns_2(capsys):
    assert main(["run", "nope.toml"]) == 2
    assert "error:" in capsys.readouterr().err
