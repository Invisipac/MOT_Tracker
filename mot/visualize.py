"""Drawing helpers: consistent per-ID colours, labels, trails, dashed 'coasting' boxes."""
from __future__ import annotations

import colorsys
from functools import lru_cache

import cv2
import numpy as np

from .detector import VEHICLE_CLASSES


@lru_cache(maxsize=None)
def color_for_id(track_id: int):
    """Golden-ratio hue stepping: consecutive IDs get well-separated colours, and a
    given ID always gets the same colour (so the ID is recognisable at a glance)."""
    h = (track_id * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)   # OpenCV is BGR


def draw_dashed_rect(img, p1, p2, color, thickness=2, dash=8):
    x1, y1 = p1
    x2, y2 = p2
    for (a, b) in (((x1, y1), (x2, y1)), ((x2, y1), (x2, y2)),
                   ((x2, y2), (x1, y2)), ((x1, y2), (x1, y1))):
        length = int(np.hypot(b[0] - a[0], b[1] - a[1]))
        for s in range(0, length, dash * 2):
            e = min(s + dash, length)
            pa = (int(a[0] + (b[0] - a[0]) * s / max(length, 1)),
                  int(a[1] + (b[1] - a[1]) * s / max(length, 1)))
            pb = (int(a[0] + (b[0] - a[0]) * e / max(length, 1)),
                  int(a[1] + (b[1] - a[1]) * e / max(length, 1)))
            cv2.line(img, pa, pb, color, thickness)


def draw_track(img, result, scale: float = 1.0, show_class: bool = True):
    x1, y1, x2, y2 = [int(round(v)) for v in result.box]
    color = color_for_id(result.track_id)
    th = max(2, int(round(2 * scale)))
    if result.matched:
        cv2.rectangle(img, (x1, y1), (x2, y2), color, th)
    else:                                   # coasting: prediction only, no detection
        draw_dashed_rect(img, (x1, y1), (x2, y2), color, th)
    label = f"ID {result.track_id}"
    if show_class:
        label += f" {VEHICLE_CLASSES.get(result.cls, '?')}"
    if not result.matched:
        label += " (pred)"
    fs = 0.55 * scale
    (tw, tht), base = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
    top = max(y1 - tht - base - 4, 0)
    cv2.rectangle(img, (x1, top), (x1 + tw + 6, top + tht + base + 4), color, -1)
    cv2.putText(img, label, (x1 + 3, top + tht + 1), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (0, 0, 0), 1, cv2.LINE_AA)


def draw_trail(img, points, color, scale: float = 1.0):
    for p, q in zip(points[:-1], points[1:]):
        cv2.line(img, p, q, color, max(1, int(round(2 * scale))), cv2.LINE_AA)


def draw_hud(img, text: str, scale: float = 1.0):
    fs = 0.7 * scale
    (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    cv2.rectangle(img, (8, 8), (16 + tw, 16 + th + base), (0, 0, 0), -1)
    cv2.putText(img, text, (12, 12 + th), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2,
                cv2.LINE_AA)
