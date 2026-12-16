from spacesim.app.engine_panel import draft_text_after


def test_draft_text_after():
    assert draft_text_after(active=True, text="12", failed=False) == "12"
    assert draft_text_after(active=False, text="12", failed=False) is None  # clicked away
    assert draft_text_after(active=False, text="bad", failed=True) == "bad"  # beside its error
    assert draft_text_after(active=True, text="bad", failed=True) == "bad"
