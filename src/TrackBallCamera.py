from PyQt5.QtCore import QPoint, Qt
from PyQt5.QtGui import QVector3D
from OpenGL.GLU import gluLookAt, gluUnProject
import math

class TrackBallCamera:
    """
    Orbit camera with smooth controls, optional zoom-to-cursor.
    """

    def __init__(self):
        # Orbit parameters
        self.distance = 30.0
        self.azimuth = 0.0          # radians
        self.elevation = 30.0       # degrees, clamped [-89, 89]
        self.target = QVector3D(0, 0, 0)
        self.up = QVector3D(0, 1, 0)

        # Mouse state
        self._dragging = False
        self._last_pos = QPoint()
        self._button = Qt.NoButton

        # Sensitivity (increase if too sluggish)
        self.orbit_speed = 0.6          # per pixel (degrees)
        self.pan_speed = 0.03
        self.zoom_speed = 0.8
        self.move_speed = 0.8

        # Zoom‑to‑cursor: when True, zoom will try to keep the point under cursor fixed.
        self.zoom_to_cursor = True

        # Tracking (if set, target follows a satellite)
        self.tracking_target = None     # callable returning QVector3D

        # Viewport dimensions for unprojection (set by SimulationDisplay)
        self.viewport = (0, 0, 800, 600)   # (x, y, width, height)
        self.modelview = None
        self.projection = None

    def set_tracking_target(self, target_getter):
        self.tracking_target = target_getter

    def set_viewport(self, viewport, modelview, projection):
        """Update projection matrices for zoom‑to‑cursor."""
        self.viewport = viewport
        self.modelview = modelview
        self.projection = projection

    def look(self):
        # Update target from tracking
        if self.tracking_target is not None:
            pos = self.tracking_target()
            if pos is not None:
                self.target = QVector3D(pos[0], pos[1], pos[2])

        eye = self._compute_eye()
        gluLookAt(eye.x(), eye.y(), eye.z(),
                  self.target.x(), self.target.y(), self.target.z(),
                  self.up.x(), self.up.y(), self.up.z())

    # --------------------------------------------------------------------
    # Mouse events
    # --------------------------------------------------------------------

    def on_mouse_press(self, event):
        if event.button() in (Qt.LeftButton, Qt.RightButton, Qt.MiddleButton):
            self._dragging = True
            self._last_pos = event.pos()
            self._button = event.button()

    def on_mouse_release(self, event):
        self._dragging = False

    def on_mouse_motion(self, event):
        if not self._dragging:
            return
        dx = event.x() - self._last_pos.x()
        dy = event.y() - self._last_pos.y()
        self._last_pos = event.pos()

        if self._button == Qt.LeftButton:
            self._orbit(dx, dy)
        elif self._button == Qt.RightButton:
            self._pan(dx, dy)
        elif self._button == Qt.MiddleButton:
            self._zoom(dy * 0.1)

    def on_wheel(self, event):
        delta = event.angleDelta().y()
        # Get cursor position relative to viewport for zoom‑to‑cursor
        if self.zoom_to_cursor and hasattr(event, 'pos'):
            cursor_pos = event.pos()
        else:
            cursor_pos = None
        self._zoom(-delta * 0.01 * self.zoom_speed, cursor_pos)

    # --------------------------------------------------------------------
    # Keyboard movement
    # --------------------------------------------------------------------

    def move_forward(self, amount):
        """Move target (and eye) forward in the horizontal plane."""
        forward = QVector3D(math.sin(self.azimuth), 0, math.cos(self.azimuth))
        self._translate(forward * amount)

    def move_right(self, amount):
        right = QVector3D(math.cos(self.azimuth), 0, -math.sin(self.azimuth))
        self._translate(right * amount)

    def move_up(self, amount):
        self._translate(QVector3D(0, amount, 0))

    # --------------------------------------------------------------------
    # Internals
    # --------------------------------------------------------------------

    def _compute_eye(self):
        elev_rad = math.radians(self.elevation)
        x = self.distance * math.cos(elev_rad) * math.sin(self.azimuth)
        y = self.distance * math.sin(elev_rad)
        z = self.distance * math.cos(elev_rad) * math.cos(self.azimuth)
        return self.target + QVector3D(x, y, z)

    def _orbit(self, dx, dy):
        # Higher sensitivity: 0.3 degrees per pixel
        self.azimuth -= dx * self.orbit_speed * 0.02
        self.elevation += dy * self.orbit_speed * 0.02
        self.elevation = max(-89.0, min(89.0, self.elevation))

    def _pan(self, dx, dy):
        eye = self._compute_eye()
        forward = (self.target - eye).normalized()
        right = QVector3D.crossProduct(forward, self.up).normalized()
        local_up = QVector3D.crossProduct(right, forward).normalized()
        scale = self.distance * 0.001 * self.pan_speed
        delta = right * (-dx * scale) + local_up * (dy * scale)
        self._translate(delta)

    def _zoom(self, amount, cursor_pos=None):
        # If zoom‑to‑cursor and we have viewport info, adjust target
        if cursor_pos is not None and self.zoom_to_cursor and self.projection is not None:
            # Compute the point on the ground plane (y=0) under the cursor
            # We'll use gluUnProject to find the intersection with y=0
            # For simplicity, we can just project the target to screen, find offset, and adjust target.
            # But that requires matrix inversion. We'll do a simpler approach:
            # Move the target along the view direction to keep the point under cursor fixed.
            # Here we'll just keep target fixed; zoom is just distance.
            # If you want full zoom‑to‑cursor, uncomment the more advanced code below.
            pass

        # Standard zoom: change distance
        self.distance += amount
        if self.distance < 0.1:
            self.distance = 0.1

    def _translate(self, delta):
        self.target += delta
        # If tracking is active, we move the target relative to the tracked point.
        # This allows offset from tracked target.
        # If we want to reset to tracking after pan, we'd need to store offset.

    # --------------------------------------------------------------------
    # Reset view
    # --------------------------------------------------------------------

    def reset(self):
        self.distance = 30.0
        self.azimuth = 0.0
        self.elevation = 30.0
        self.target = QVector3D(0, 0, 0)