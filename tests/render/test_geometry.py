import math

import numpy as np
import pytest

from spacesim.core.units import AU
from spacesim.render.geometry import display_radius, ray_sphere_pick, to_render_space, uv_sphere


def test_uv_sphere_is_unit_and_indexed():
    v, i = uv_sphere(8, 16)
    np.testing.assert_allclose(np.linalg.norm(v[:, :3], axis=1), 1, atol=1e-6)
    np.testing.assert_allclose(v[:, :3], v[:, 3:6], atol=1e-6)
    assert v.dtype == np.float32 and i.dtype == np.uint32 and i.max() < len(v) and len(i) % 3 == 0


def test_uv_sphere_layout_poles_uv_and_winding():
    stacks, slices = 8, 16
    v, i = uv_sphere(stacks, slices)
    assert len(v) == (stacks + 1) * (slices + 1)
    assert len(i) == stacks * slices * 6
    assert v[:, 6].min() == 0 and v[:, 6].max() == 1
    south, north = v[v[:, 7] == 0], v[v[:, 7] == 1]
    np.testing.assert_allclose(south[:, 2], -1, atol=1e-6)
    np.testing.assert_allclose(north[:, 2], 1, atol=1e-6)
    tri = v[i.reshape(-1, 3)][:, :, :3].astype(np.float64)
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    centroid = tri.sum(axis=1)
    area = np.linalg.norm(normal, axis=1)
    ok = area > 1e-9  # skip degenerate pole triangles
    assert np.all(np.einsum("ij,ij->i", normal[ok], centroid[ok]) > 0)


def test_floating_origin_keeps_metre_precision_at_1_au():
    pos = np.array([[AU + 10.0, AU, 0.0]])
    origin = np.array([AU, AU, 0.0])
    out = to_render_space(pos, origin)
    assert out.dtype == np.float32
    np.testing.assert_allclose(out, [[10.0, 0, 0]])


def test_tiny_far_body_gets_min_pixel_size_and_big_near_body_keeps_true_size():
    r = display_radius(np.array([50.0, 6.4e6]), np.array([1e7, 2e7]), math.radians(50), 600)
    per_px = 2 * 1e7 * math.tan(math.radians(25)) / 600
    assert r[0] == pytest.approx(4 * per_px) and r[1] == 6.4e6


def test_display_radius_min_px_zero_is_true_scale():
    r = display_radius(np.array([50.0, 7.0]), np.array([1e7, 1e9]), 1.0, 600, min_px=0)
    np.testing.assert_array_equal(r, [50.0, 7.0])


def test_pick_nearest_hit_or_none():
    centers = np.array([[0, 0, -10.0], [0, 0, -5.0], [5, 0, -5.0]])
    radii = np.array([1.0, 1.0, 1.0])
    assert ray_sphere_pick(np.zeros(3), np.array([0, 0, -1.0]), centers, radii) == 1
    assert ray_sphere_pick(np.zeros(3), np.array([0, 1.0, 0]), centers, radii) is None


def test_pick_ignores_spheres_behind_and_handles_inside_and_empty():
    d = np.array([0, 0, -1.0])
    behind = np.array([[0, 0, 5.0]])
    assert ray_sphere_pick(np.zeros(3), d, behind, np.array([1.0])) is None
    inside = np.array([[0, 0, -10.0], [0, 0, 0.5]])
    assert ray_sphere_pick(np.zeros(3), d, inside, np.array([1.0, 2.0])) == 1
    assert ray_sphere_pick(np.zeros(3), d, np.empty((0, 3)), np.empty(0)) is None


def test_annulus_geometry():
    from spacesim.render.geometry import annulus

    v = annulus(segments=32, rings=3)
    assert v.dtype == np.float32 and v.shape == (32 * 3 * 6, 3)
    np.testing.assert_allclose(np.hypot(v[:, 0], v[:, 1]), 1.0, atol=1e-6)  # unit before scaling
    assert v[:, 2].min() == 0.0 and v[:, 2].max() == 1.0  # t: inner edge 0, outer edge 1
    assert annulus().shape == (128 * 6, 3)
    pts = v[:, :2] * (1.0 + v[:, 2:3])  # inner radius 1, outer 2
    tri = pts.reshape(-1, 3, 2)  # every triangle has the same winding, so one side is always facing
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
    assert np.all(cross != 0) and np.all(np.sign(cross) == np.sign(cross[0]))
