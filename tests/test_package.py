import spacesim


def test_version():
    assert spacesim.__version__ == "0.3.0"


def test_default_paths_resolve_from_any_cwd(tmp_path, monkeypatch):  # final review M2
    monkeypatch.chdir(tmp_path)
    from spacesim.app.main import DEFAULT_SCENARIO
    from spacesim.core.scenario import load_scenario
    from spacesim.paths import TEXTURE_DIR

    assert load_scenario(DEFAULT_SCENARIO).name
    from spacesim.render.textures import TextureCache, resolve_texture

    cache = TextureCache(None)  # type: ignore[arg-type]  # the ctx is unused until get()
    assert resolve_texture("earth_day.jpg", cache.search_dirs) is not None
    assert cache.search_dirs == [TEXTURE_DIR]
