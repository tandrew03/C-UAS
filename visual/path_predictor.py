"""Kalman image-space trajectory predictor from Sonia."""

import numpy as np


class PathPredictor:
    def __init__(self, accel_noise=300.0):
        self.q = accel_noise            # how quickly the drone may change speed (pixels/s^2); higher = reacts faster
        self.x = None                   # state [x, y, vx, vy]
        self.P = None                   # uncertainty
        self.t = None                   # time of the current state (s)

    def reset(self):
        self.x = self.P = self.t = None

    @property
    def active(self):
        return self.x is not None

    def _propagate(self, dt):
        F = np.array([[1, 0, dt, 0], [0, 1, 0, dt], [0, 0, 1, 0], [0, 0, 0, 1]], float)
        G = np.array([[dt * dt / 2, 0], [0, dt * dt / 2], [dt, 0], [0, dt]], float)
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + (G @ G.T) * self.q ** 2

    def update(self, cx, cy, t, meas_std=4.0):
        """Feed one measured centre (pixels) at time t (seconds)."""
        z = np.array([cx, cy], float)
        R = np.eye(2) * meas_std ** 2
        if self.x is None:
            self.x = np.array([cx, cy, 0.0, 0.0])
            self.P = np.diag([meas_std ** 2, meas_std ** 2, 200.0 ** 2, 200.0 ** 2])
            self.t = t
            return
        self._propagate(max(t - self.t, 1e-3))
        self.t = t
        H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (z - H @ self.x)
        self.P = (np.eye(4) - K @ H) @ self.P

    def position_at(self, t):
        """Predicted (x, y) at a future time t."""
        dt = t - self.t
        return self.x[0] + self.x[2] * dt, self.x[1] + self.x[3] * dt

    def future_path(self, t_now, horizon, n=10):
        """n predicted points from now to now + horizon seconds."""
        return [self.position_at(t_now + horizon * k / n) for k in range(1, n + 1)]

    @property
    def velocity(self):
        return float(self.x[2]), float(self.x[3])
