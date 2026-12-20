"""Pure-NumPy geometry helpers for the viewer: mesh, floating origin, sizing, picking."""

from __future__ import annotations

import math

import numpy as np


def uv_sphere(stacks: int = 48, slices: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Unit sphere with +z as the pole.

    Returns ``(V, 8)`` float32 vertices ``[x, y, z, nx, ny, nz, u, v]`` and a uint32 triangle
    index array. The seam column is duplicated, giving ``(stacks+1) * (slices+1)`` vertices, so
    ``u = slice/slices`` runs 0 to 1. ``v = stack/stacks`` is 0 at the south pole (-z) and 1 at
    the north pole (+z). Triangles are counter-clockwise seen from outside.
    """
    v = np.linspace(0.0, 1.0, stacks + 1)
    u = np.linspace(0.0, 1.0, slices + 1)
    lat = (v - 0.5) * math.pi
    lon = u * 2.0 * math.pi
    lat_g, lon_g = np.meshgrid(lat, lon, indexing="ij")
    v_g, u_g = np.meshgrid(v, u, indexing="ij")
    x = np.cos(lat_g) * np.cos(lon_g)
    y = np.cos(lat_g) * np.sin(lon_g)
    z = np.sin(lat_g)
    verts = np.stack([x, y, z, x, y, z, u_g, v_g], axis=-1).reshape(-1, 8).astype(np.float32)

    row = slices + 1
    a = (np.arange(stacks)[:, None] * row + np.arange(slices)[None, :]).ravel()
    b, c, d = a + 1, a + row, a + row + 1
    idx = np.stack([a, b, d, a, d, c], axis=-1).reshape(-1).astype(np.uint32)
    return verts, idx


def annulus(segments: int = 128, rings: int = 1) -> np.ndarray:
    """Unit annulus as a non-indexed triangle list of ``(cos, sin, t)`` float32 vertices.

    ``t`` runs 0 at the inner edge to 1 at the outer edge, so a shader gets the radius from
    ``mix(inner, outer, t)`` and the in-plane direction from ``(cos, sin)``. ``rings`` radial
    subdivisions let a shader interpolate a varying profile across the width.
    """
    ang = np.linspace(0.0, 2.0 * math.pi, segments, endpoint=False)
    t = np.linspace(0.0, 1.0, rings + 1)
    verts = np.empty((rings + 1, segments, 3), dtype=np.float32)
    verts[..., 0] = np.cos(ang)
    verts[..., 1] = np.sin(ang)
    verts[..., 2] = t[:, None]
    k = np.arange(segments)
    nxt = (k + 1) % segments
    quads = []
    for ring in range(rings):
        a, b = ring * segments + k, ring * segments + nxt
        c, d = a + segments, b + segments
        quads.append(np.stack([a, b, c, b, d, c], axis=1).ravel())
    return verts.reshape(-1, 3)[np.concatenate(quads)]


def to_render_space(pos: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Subtract the floating origin in float64, then cast to float32."""
    return (np.asarray(pos, dtype=np.float64) - np.asarray(origin, dtype=np.float64)).astype(
        np.float32
    )


def display_radius(
    true_radius: np.ndarray,
    distance: np.ndarray,
    fov_y: float,
    viewport_h: int,
    min_px: float = 4.0,
) -> np.ndarray:
    """Radius to draw: the true radius, but never smaller than ``min_px`` pixels on screen."""
    per_px = 2.0 * np.asarray(distance, dtype=np.float64) * math.tan(fov_y / 2.0) / viewport_h
    return np.maximum(true_radius, min_px * per_px)


def ray_sphere_pick(
    origin: np.ndarray,
    direction: np.ndarray,
    centers: np.ndarray,
    radii: np.ndarray,
) -> int | None:
    """Row of the nearest sphere hit by the ray, or None.

    ``direction`` must be a unit vector. A ray origin inside a sphere counts as a hit at
    distance 0. Spheres wholly behind the origin are ignored.
    """
    centers = np.asarray(centers, dtype=np.float64)
    if len(centers) == 0:
        return None
    radii = np.asarray(radii, dtype=np.float64)
    oc = centers - np.asarray(origin, dtype=np.float64)
    t_mid = oc @ np.asarray(direction, dtype=np.float64)  # distance along ray to closest approach
    perp2 = np.einsum("ij,ij->i", oc, oc) - t_mid * t_mid
    r2 = radii * radii
    half = np.sqrt(np.maximum(r2 - perp2, 0.0))
    t_near = t_mid - half
    t_far = t_mid + half
    hit = (perp2 <= r2) & (t_far >= 0.0)
    if not hit.any():
        return None
    t = np.where(hit, np.maximum(t_near, 0.0), np.inf)
    return int(np.argmin(t))
