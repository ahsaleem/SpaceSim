"""Orbit camera maths (pure NumPy, row-major float64, OpenGL conventions)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

_NEAR = 1.0
_FAR = 1e16
_ORBIT_RAD_PER_PX = 0.005
_PITCH_LIMIT = math.pi / 2 - 0.01
_ZOOM_BASE = 0.85


def look_at(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    """View matrix; the camera looks down -z."""
    eye = np.asarray(eye, dtype=np.float64)
    f = np.asarray(target, dtype=np.float64) - eye
    f /= np.linalg.norm(f)
    s = np.cross(f, np.asarray(up, dtype=np.float64))
    s /= np.linalg.norm(s)
    u = np.cross(s, f)
    m = np.eye(4)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[:3, 3] = -m[:3, :3] @ eye
    return m


def perspective(fov_y: float, aspect: float, near: float, far: float) -> np.ndarray:
    """OpenGL projection: z = -near maps to NDC -1, z = -far to +1."""
    t = 1.0 / math.tan(fov_y / 2)
    m = np.zeros((4, 4))
    m[0, 0] = t / aspect
    m[1, 1] = t
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


@dataclass
class OrbitCamera:
    target_id: int | None = None
    distance: float = 3e7
    yaw: float = 0.6
    pitch: float = 0.4
    fov_y: float = math.radians(50)
    min_distance: float = 1.0
    max_distance: float = 1e15

    def eye_offset(self) -> np.ndarray:
        """Eye position relative to the target (+z up)."""
        cp = math.cos(self.pitch)
        return self.distance * np.array(
            [cp * math.cos(self.yaw), cp * math.sin(self.yaw), math.sin(self.pitch)]
        )

    def view(self) -> np.ndarray:
        return look_at(self.eye_offset(), np.zeros(3), np.array([0.0, 0.0, 1.0]))

    def projection(self, aspect: float) -> np.ndarray:
        return perspective(self.fov_y, aspect, _NEAR, _FAR)

    def orbit(self, dx_px: float, dy_px: float) -> None:
        self.yaw += dx_px * _ORBIT_RAD_PER_PX
        self.pitch = float(
            np.clip(self.pitch + dy_px * _ORBIT_RAD_PER_PX, -_PITCH_LIMIT, _PITCH_LIMIT)
        )

    def zoom(self, wheel: float) -> None:
        d = self.distance * _ZOOM_BASE**wheel
        self.distance = float(np.clip(d, self.min_distance, self.max_distance))

    def screen_ray(self, x: float, y: float, w: int, h: int) -> tuple[np.ndarray, np.ndarray]:
        """Ray through pixel (x, y), origin top-left, in target-relative space."""
        ndc_x = 2.0 * x / w - 1.0
        ndc_y = 1.0 - 2.0 * y / h
        t = math.tan(self.fov_y / 2)
        d_cam = np.array([ndc_x * t * (w / h), ndc_y * t, -1.0])
        d = self.view()[:3, :3].T @ d_cam
        return self.eye_offset(), d / np.linalg.norm(d)


def project_to_screen(
    points: np.ndarray, view: np.ndarray, proj: np.ndarray, w: int, h: int
) -> tuple[np.ndarray, np.ndarray]:
    """Pixel coordinates (origin top-left) and in-front-of-camera flags."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    homo = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    clip = homo @ (proj @ view).T
    cw = clip[:, 3]
    visible = cw > 0
    safe_w = np.where(np.abs(cw) < 1e-300, 1e-300, cw)
    ndc = clip[:, :2] / safe_w[:, None]
    px = np.empty((len(pts), 2))
    px[:, 0] = (ndc[:, 0] + 1) / 2 * w
    px[:, 1] = (1 - ndc[:, 1]) / 2 * h
    return np.nan_to_num(px, nan=0.0, posinf=0.0, neginf=0.0), visible
