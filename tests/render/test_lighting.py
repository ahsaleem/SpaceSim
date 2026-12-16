import numpy as np

from spacesim.core.bodies import Body, BodyKind
from spacesim.core.world import World
from spacesim.render.lighting import COLOR_TEMPERATURES, LightMode, select_lights
from spacesim.render.renderer import RenderOptions

CAM = np.array([0.0, 0.0, -1.0])


def test_five_stars_pick_four_strongest_by_mass_over_distance_squared():
    w = World()
    # strength = mass / d^2: 1, 4, 9 (mass 9, d 1), 0.25 (mass 1, d 2) ... star 4 is weakest
    for name, mass, x in [("a", 1.0, 1.0), ("b", 4.0, 1.0), ("c", 9.0, 1.0), ("d", 1.0, 2.0), ("e", 2.0, 1.0)]:
        w.add(Body(name, "star", mass, 1.0), [x, 0, 0], [0, 0, 0])
    lights = select_lights(w, np.zeros(3), CAM, RenderOptions())
    picked = sorted(float(l.position[0]) for l in lights)
    assert len(lights) == 4
    assert picked == [1.0, 1.0, 1.0, 1.0]  # "d" at x=2 is dropped
    assert all(l.direction is None for l in lights)


def test_ties_break_by_row():
    w = World()
    for k in range(5):
        w.add(Body(f"s{k}", "star", 1.0, 1.0), [0, float(k), 0], [0, 0, 0])
        w.pos[k] = [1.0, 0.0, 0.0]  # identical strength
        w.bodies[k].color = (k / 10, 0.0, 0.0)
    lights = select_lights(w, np.zeros(3), CAM, RenderOptions())
    assert [round(float(l.color[0]), 1) for l in lights] == [0.0, 0.1, 0.2, 0.3]


def test_emits_light_planet_is_a_light(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    earth = w.find("Earth")
    earth.emits_light = True
    lights = select_lights(w, np.zeros(3), CAM, RenderOptions())
    assert len(lights) == 2
    assert any(np.allclose(l.position, w.pos[w.index_of(earth.id)]) for l in lights)


def test_no_emitters_gives_directional_from_x():
    lights = select_lights(World(), np.zeros(3), CAM, RenderOptions())
    assert lights[0].direction.tolist() == [1, 0, 0]
    assert lights[0].position is None


def test_no_emitters_in_nonempty_world_gives_directional(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    w.bodies[0].kind = BodyKind.PLANET
    lights = select_lights(w, np.zeros(3), CAM, RenderOptions())
    assert len(lights) == 1 and lights[0].direction.tolist() == [1, 0, 0]


def test_headlight_follows_camera(sun_earth_moon_iss):
    cam_dir = np.array([0.0, 2.0, 0.0])
    lights = select_lights(
        sun_earth_moon_iss, np.zeros(3), cam_dir, RenderOptions(light_mode=LightMode.HEADLIGHT)
    )
    assert len(lights) == 1 and lights[0].position is None
    assert np.allclose(lights[0].direction, [0.0, -1.0, 0.0])


def test_fixed_direction(sun_earth_moon_iss):
    opts = RenderOptions(light_mode=LightMode.FIXED, fixed_direction=(0.0, 0.0, 3.0))
    (light,) = select_lights(sun_earth_moon_iss, np.zeros(3), CAM, opts)
    assert np.allclose(light.direction, [0.0, 0.0, 1.0])


def test_colour_is_body_times_global_times_intensity(sun_earth_moon_iss):
    w = sun_earth_moon_iss
    sun = w.bodies[0]
    opts = RenderOptions(light_intensity=2.0, light_color=COLOR_TEMPERATURES["2000 K"])
    (light,) = select_lights(w, np.zeros(3), CAM, opts)
    expected = np.asarray(sun.color, dtype=float) * np.array([1.0, 0.6, 0.3]) * 2.0
    assert np.allclose(light.color, expected)


def test_option_defaults():
    o = RenderOptions()
    assert (o.light_intensity, o.ambient, o.light_mode) == (1.0, 0.04, LightMode.STARS)
    assert o.fixed_direction == (1, 0, 0) and o.show_labels and o.trail_length == 400
