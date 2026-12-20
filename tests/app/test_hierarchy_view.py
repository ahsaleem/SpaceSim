from spacesim.app.hierarchy_view import (
    MENU_GROUP,
    Node,
    around_text,
    chunk_children,
    focus_choices,
    remove_message,
    tree,
)
from spacesim.core.bodies import Body
from spacesim.core.scenario import load_scenario
from spacesim.core.world import World


def test_tree_nests_by_parent(sun_earth_moon_iss):
    roots = tree(sun_earth_moon_iss)
    assert [n.name for n in roots] == ["Sun"]
    earth = roots[0].children[0]
    assert earth.name == "Earth"
    assert [n.name for n in earth.children] == ["Moon", "ISS"]


def test_tree_orphan_is_root():
    w = World()
    w.add(Body("Lost", "asteroid", 1.0, 1.0, parent_id=999), [0, 0, 0], [0, 0, 0])
    assert [n.name for n in tree(w)] == ["Lost"]


def test_few_children_one_unnamed_group():
    kids = [Node(i, f"S{i}", []) for i in range(MENU_GROUP)]
    assert chunk_children(kids) == [("", kids)]


def test_thousand_children_chunked_by_fifty():  # Review Focus 5
    groups = chunk_children([Node(i, f"S{i:04d}", []) for i in range(1000)])
    assert len(groups) == 20 and all(len(g) == 50 for _, g in groups)
    assert groups[0][0] == "S0000 … S0049"


def test_remove_message_names_children_and_new_parent(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    assert remove_message(w, w.find("Earth").id) == (
        "Remove Earth? Moon and 1 satellite will orbit Sun instead."
    )


def test_remove_message_leaf_and_root(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    assert remove_message(w, w.find("ISS").id) == "Remove ISS?"
    assert remove_message(w, w.find("Sun").id) == "Remove Sun? Earth will drift freely."


def test_remove_message_plural_satellites():
    w = World()
    p = w.add(Body("P", "planet", 1e24, 1e6), [0, 0, 0], [0, 0, 0])
    for n in ("A", "B"):
        w.add(Body(n, "satellite", 1.0, 1.0, parent_id=p), [1e7, 0, 0], [0, 0, 0])
    assert remove_message(w, p) == "Remove P? 2 satellites will drift freely."


def test_focus_choices_indented_depth_first(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    names = [name for _, name in focus_choices(w)]
    assert names == ["Sun", "  Earth", "    Moon", "    ISS"]
    assert focus_choices(w)[1][0] == w.find("Earth").id


def test_focus_choices_empty_world():  # Review Focus 4
    assert focus_choices(World()) == []


def test_request_open_remembers_parent():
    from spacesim.app import add_body_dialog

    add_body_dialog.request_open(None, 7)
    assert add_body_dialog._dlg["request"] and add_body_dialog._dlg["parent_id"] == 7
    add_body_dialog.request_open(None)
    assert add_body_dialog._dlg["parent_id"] is None
    add_body_dialog._dlg["request"] = False


def test_duplicate_names_stay_distinct_by_id():
    w = World()
    p = w.add(Body("P", "planet", 1e24, 1e6), [0, 0, 0], [0, 0, 0])
    a = w.add(Body("Twin", "moon", 1.0, 1.0, parent_id=p), [1e7, 0, 0], [0, 0, 0])
    b = w.add(Body("Twin", "moon", 1.0, 1.0, parent_id=p), [2e7, 0, 0], [0, 0, 0])
    assert [n.body_id for n in tree(w)[0].children] == [a, b]
    assert [i for i, _ in focus_choices(w)] == [p, a, b]


def test_around_text_names_both_stars_for_a_circumbinary_planet(sun_earth_moon_iss):
    w = load_scenario("scenarios/binary_star.toml").simulation.world
    star_a = w.find("Star A").id
    assert around_text(w, w.find("Tatooine").id, star_a) == "Star A + Star B"
    assert around_text(w, w.find("Star B").id, star_a) == "Star A"
    sem = sun_earth_moon_iss
    assert around_text(sem, sem.find("Moon").id, sem.find("Earth").id) == "Earth"
