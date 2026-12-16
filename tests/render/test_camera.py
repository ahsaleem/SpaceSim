import math

import numpy as np
import pytest

from spacesim.render.camera import OrbitCamera, look_at, perspective, project_to_screen


def test_look_at_puts_target_on_negative_z():
    v = look_at(np.array([0, -10.0, 0]), np.zeros(3), np.array([0, 0, 1.0]))
    p = v @ np.array([0, 0, 0, 1.0])
    np.testing.assert_allclose(p[:3], [0, 0, -10], atol=1e-12)


def test_center_ray_points_at_target():
    cam = OrbitCamera(distance=1e7)
    o, d = cam.screen_ray(400, 300, 800, 600)
    np.testing.assert_allclose(o, cam.eye_offset())
    np.testing.assert_allclose(d, -cam.eye_offset() / 1e7, atol=1e-9)


def test_target_projects_to_screen_center():
    cam = OrbitCamera(distance=5e6)
    px, ok = project_to_screen(np.zeros((1, 3)), cam.view(), cam.projection(800 / 600), 800, 600)
    assert ok[0]
    assert px[0] == pytest.approx([400, 300])


def test_zoom_is_clamped():
    cam = OrbitCamera(distance=1e7, min_distance=6.7e6)
    cam.zoom(1000)
    assert cam.distance == 6.7e6
    cam.zoom(-1000)
    assert cam.distance == 1e15


def test_pitch_is_clamped():
    cam = OrbitCamera()
    cam.orbit(0, 1e6)
    assert abs(cam.pitch) < math.pi / 2


def test_perspective_maps_near_and_far_to_ndc():
    p = perspective(math.radians(50), 1.5, 1.0, 1e16)
    n = p @ np.array([0, 0, -1.0, 1])
    f = p @ np.array([0, 0, -1e16, 1])
    assert n[2] / n[3] == pytest.approx(-1)
    assert f[2] / f[3] == pytest.approx(1)


def test_point_behind_camera_not_visible_and_finite():
    cam = OrbitCamera(distance=5e6)
    behind = 2 * cam.eye_offset()[None, :]
    px, ok = project_to_screen(behind, cam.view(), cam.projection(1.0), 800, 600)
    assert not ok[0]
    assert np.all(np.isfinite(px))


def test_off_centre_projection_round_trips_through_screen_ray():
    cam = OrbitCamera(distance=1e7, yaw=1.1, pitch=-0.3)
    w, h = 800, 600
    point = np.array([2.1e6, -1.3e6, 2.5e6])
    px, ok = project_to_screen(point[None, :], cam.view(), cam.projection(w / h), w, h)
    assert ok[0]
    x, y = px[0]
    assert abs(x - w / 2) > 50 and abs(y - h / 2) > 50  # genuinely off-centre in x and y
    o, d = cam.screen_ray(x, y, w, h)
    v = point - o
    miss = np.linalg.norm(v - (v @ d) * d)
    assert miss <= 1e-6 * np.linalg.norm(v)
