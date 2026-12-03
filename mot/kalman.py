"""Constant-velocity Kalman filter for bounding boxes, written from scratch.

State   x = [cx, cy, a, h, vcx, vcy, va, vh]^T   (8-D)
Measure z = [cx, cy, a, h]^T                      (4-D)

Model (one time step = one video frame, dt = 1)::

    x_k = F x_{k-1} + w,   w ~ N(0, Q)       F = [[I, I], [0, I]]
    z_k = H x_k     + v,   v ~ N(0, R)       H = [I, 0]

Noise is scaled by the current box height ``h`` so that a vehicle that is far
away (small h, few pixels of motion) and one that is close (large h, many
pixels of motion) are treated consistently. The weights follow the heuristics
popularised by SORT / DeepSORT (Bewley et al. 2016, Wojke et al. 2017), which
are a sensible starting point; they should be tuned (or learned) per scene.

Predict::      x^- = F x          P^- = F P F^T + Q
Update::       y = z - H x^-      S = H P^- H^T + R      K = P^- H^T S^-1
               x = x^- + K y      P = (I-KH) P^- (I-KH)^T + K R K^T   (Joseph form)

The filter is *stateless* (it operates on (mean, covariance) pairs that each
track owns), so one filter object serves every track.
"""
from __future__ import annotations

import numpy as np
import scipy.linalg

# 0.999 quantile of chi-square with 4 degrees of freedom (4-D measurement).
CHI2_4DOF_999 = 18.467
CHI2_4DOF_95 = 9.4877


class KalmanBoxFilter:
    def __init__(self, std_pos: float = 1 / 20, std_vel: float = 1 / 160):
        self.std_pos = std_pos
        self.std_vel = std_vel
        self.F = np.eye(8)
        for i in range(4):
            self.F[i, i + 4] = 1.0  # position += velocity * dt (dt = 1 frame)
        self.H = np.eye(4, 8)

    # ------------------------------------------------------------------ noise
    def _process_noise(self, h: float) -> np.ndarray:
        sp, sv = self.std_pos * h, self.std_vel * h
        # aspect-ratio noise is absolute (a is dimensionless), hence 1e-2 / 1e-5
        return np.diag(np.square([sp, sp, 1e-2, sp, sv, sv, 1e-5, sv]))

    def _measurement_noise(self, h: float) -> np.ndarray:
        sp = self.std_pos * h
        return np.diag(np.square([sp, sp, 1e-1, sp]))

    # -------------------------------------------------------------- operations
    def initiate(self, z: np.ndarray):
        """Create (mean, cov) from the first measurement. Velocity starts at 0
        with a large uncertainty, so the filter trusts early measurements."""
        mean = np.r_[z, np.zeros(4)]
        h = z[3]
        sp, sv = self.std_pos * h, self.std_vel * h
        cov = np.diag(np.square([2 * sp, 2 * sp, 1e-2, 2 * sp,
                                 10 * sv, 10 * sv, 1e-5, 10 * sv]))
        return mean, cov

    def predict(self, mean: np.ndarray, cov: np.ndarray):
        Q = self._process_noise(max(mean[3], 1.0))
        mean = self.F @ mean
        cov = self.F @ cov @ self.F.T + Q
        mean[3] = max(mean[3], 2.0)  # a coasting track must never get negative height
        return mean, cov

    def project(self, mean: np.ndarray, cov: np.ndarray):
        """Map the state distribution into measurement space -> (H x, S)."""
        R = self._measurement_noise(max(mean[3], 1.0))
        return self.H @ mean, self.H @ cov @ self.H.T + R

    def update(self, mean: np.ndarray, cov: np.ndarray, z: np.ndarray):
        pm, S = self.project(mean, cov)
        # K = P H^T S^-1 solved through a Cholesky factorisation (no explicit inverse)
        chol = scipy.linalg.cho_factor(S, lower=True, check_finite=False)
        K = scipy.linalg.cho_solve(chol, (cov @ self.H.T).T, check_finite=False).T
        new_mean = mean + K @ (z - pm)
        I_KH = np.eye(8) - K @ self.H
        R = self._measurement_noise(max(mean[3], 1.0))
        new_cov = I_KH @ cov @ I_KH.T + K @ R @ K.T  # Joseph form: stays symmetric PSD
        return new_mean, new_cov

    def gating_distance(self, mean, cov, measurements: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of each measurement (N, 4) to the
        track's predicted measurement distribution -> (N,).

        d^2 = (z - H x)^T S^-1 (z - H x) ~ chi-square(4) if the model is right.
        """
        pm, S = self.project(mean, cov)
        chol = scipy.linalg.cholesky(S, lower=True, check_finite=False)
        d = np.asarray(measurements, dtype=float) - pm
        y = scipy.linalg.solve_triangular(chol, d.T, lower=True, check_finite=False)
        return np.sum(y * y, axis=0)
