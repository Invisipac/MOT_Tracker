"""Bounding-box utilities.

Conventions
-----------
* ``tlbr``  : (x1, y1, x2, y2) corner format - what detectors give us.
* ``xyah``  : (cx, cy, a, h) where ``a = w / h`` is the aspect ratio.
  This is the measurement space of the Kalman filter. Using (a, h) instead of
  (w, h) decouples "how tall is the vehicle" (changes a lot with perspective)
  from "what shape is it" (nearly constant), which makes the constant-velocity
  model a much better fit.
"""
from __future__ import annotations

import numpy as np


def tlbr_to_xyah(tlbr: np.ndarray) -> np.ndarray:
    """(..., 4) corner boxes -> (cx, cy, aspect, height)."""
    tlbr = np.asarray(tlbr, dtype=float)
    w = tlbr[..., 2] - tlbr[..., 0]
    h = tlbr[..., 3] - tlbr[..., 1]
    cx = tlbr[..., 0] + w / 2.0
    cy = tlbr[..., 1] + h / 2.0
    return np.stack([cx, cy, w / np.maximum(h, 1e-6), h], axis=-1)


def xyah_to_tlbr(xyah: np.ndarray) -> np.ndarray:
    """(..., 4) (cx, cy, aspect, height) -> corner boxes."""
    xyah = np.asarray(xyah, dtype=float)
    cx, cy, a, h = xyah[..., 0], xyah[..., 1], xyah[..., 2], xyah[..., 3]
    w = a * h
    return np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=-1)


def inflate(tlbr: np.ndarray, frac: float) -> np.ndarray:
    """Grow a box by ``frac`` of its own width/height on every side."""
    x1, y1, x2, y2 = tlbr
    dw, dh = (x2 - x1) * frac, (y2 - y1) * frac
    return np.array([x1 - dw, y1 - dh, x2 + dw, y2 + dh], dtype=float)


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two sets of tlbr boxes -> (len(a), len(b))."""
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.clip(br - tl, 0, None).prod(axis=2)
    area_a = (a[:, 2] - a[:, 0]).clip(0) * (a[:, 3] - a[:, 1]).clip(0)
    area_b = (b[:, 2] - b[:, 0]).clip(0) * (b[:, 3] - b[:, 1]).clip(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.maximum(union, 1e-9)
