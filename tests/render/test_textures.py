from spacesim.render.textures import resolve_texture


def test_resolve_existing_and_missing(tmp_path):
    (tmp_path / "a.jpg").write_bytes(b"x")
    assert resolve_texture("a.jpg", [tmp_path]) == tmp_path / "a.jpg"
    assert resolve_texture("nope.jpg", [tmp_path]) is None  # Review Focus 3
    assert resolve_texture(None, [tmp_path]) is None
