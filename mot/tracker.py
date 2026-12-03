"""Tracking-by-detection with a Kalman motion model and Hungarian association.

Every frame:

1. **Predict**  - propagate every track's Kalman state one frame forward.
2. **Stage 1**  - match *confirmed* tracks (including coasting/"lost" ones) with
                  HIGH-confidence detections by IoU (Hungarian).
3. **Stage 2**  - match the still-unmatched tracks that were visible last frame
                  with LOW-confidence detections. Partially occluded vehicles
                  usually produce weak detections; using them keeps the ID alive
                  instead of throwing information away (idea from ByteTrack,
                  Zhang et al. 2022 - implemented independently here).
4. **Stage 3**  - match *tentative* tracks with the remaining high-confidence
                  detections.
5. **Update**   - Kalman-correct matched tracks; unmatched tracks keep
                  coasting on their prediction.
6. **Birth / death** - unmatched high-confidence detections start tentative
                  tracks (confirmed after ``min_hits`` consecutive hits);
                  tracks unseen for more than ``max_age`` frames are deleted.

Track lifecycle: TENTATIVE -> CONFIRMED -> (coasting while unmatched) -> deleted.
IDs are handed out on confirmation so the visible ID sequence has no gaps from
spurious tentatives.

An ``events`` log (born / lost / recovered / deleted) is kept so occlusions can
be located and analysed after the run (see ``mot/analysis.py``).
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional

import numpy as np

from .association import associate
from .boxes import inflate, iou_matrix, tlbr_to_xyah, xyah_to_tlbr
from .kalman import CHI2_4DOF_999, KalmanBoxFilter


class TrackState(IntEnum):
    TENTATIVE = 1
    CONFIRMED = 2


@dataclass
class TrackerConfig:
    high_thresh: float = 0.5       # detections >= this: stage 1 / stage 3 / births
    low_thresh: float = 0.1        # detections in [low, high): stage 2 only
    min_iou_first: float = 0.3     # minimum IoU to accept a stage-1 match
    min_iou_second: float = 0.4    # stricter: low-conf boxes are noisier
    min_iou_tentative: float = 0.3
    max_age: int = 30              # frames a confirmed track may coast unmatched
    min_hits: int = 3              # consecutive hits needed to confirm a track
    lost_box_growth: float = 0.03  # per missed frame, widen predicted box (cap 0.5)
    use_mahalanobis_gate: bool = False
    mahalanobis_thresh: float = CHI2_4DOF_999


@dataclass
class TrackResult:
    track_id: int
    box: np.ndarray        # tlbr
    conf: float
    cls: int
    matched: bool          # False -> box is a pure Kalman prediction (coasting)


class Track:
    def __init__(self, box, conf, cls, kf: KalmanBoxFilter, frame_idx: int):
        self.mean, self.cov = kf.initiate(tlbr_to_xyah(box))
        self.track_id: Optional[int] = None
        self.state = TrackState.TENTATIVE
        self.hits = 1
        self.time_since_update = 0   # 0 = matched this frame
        self.conf = float(conf)
        self.class_votes: Counter = Counter({int(cls): 1})
        self.last_box = np.asarray(box, dtype=float)   # last *observed* box
        self.start_frame = frame_idx
        self.last_seen_frame = frame_idx
        self.gap_before_update = 0

    # ---------------------------------------------------------------- dynamics
    def predict(self, kf: KalmanBoxFilter):
        self.mean, self.cov = kf.predict(self.mean, self.cov)
        self.time_since_update += 1

    def update(self, kf: KalmanBoxFilter, box, conf, cls, frame_idx: int):
        self.gap_before_update = self.time_since_update - 1   # frames missed
        self.mean, self.cov = kf.update(self.mean, self.cov, tlbr_to_xyah(box))
        self.hits += 1
        self.time_since_update = 0
        self.conf = float(conf)
        self.class_votes[int(cls)] += 1
        self.last_box = np.asarray(box, dtype=float)
        self.last_seen_frame = frame_idx

    # ----------------------------------------------------------------- queries
    @property
    def cls(self) -> int:
        """Majority-vote class: detectors flip car/truck/bus on the same vehicle."""
        return self.class_votes.most_common(1)[0][0]

    @property
    def box(self) -> np.ndarray:
        return xyah_to_tlbr(self.mean[:4])

    def search_box(self, growth: float) -> np.ndarray:
        """Predicted box, widened the longer the track has been coasting.
        Accounts for growing positional uncertainty when there are no measurements."""
        missed = max(self.time_since_update - 1, 0)
        return inflate(self.box, min(growth * missed, 0.5)) if missed else self.box


class Tracker:
    def __init__(self, config: Optional[TrackerConfig] = None,
                 kf: Optional[KalmanBoxFilter] = None):
        self.cfg = config or TrackerConfig()
        self.kf = kf or KalmanBoxFilter()
        self.tracks: List[Track] = []
        self.frame_idx = 0
        self._next_id = 1
        self.events: List[dict] = []

    # --------------------------------------------------------------- main step
    def update(self, detections: np.ndarray) -> List[TrackResult]:
        """``detections``: (N, 6) array of [x1, y1, x2, y2, conf, cls]."""
        cfg = self.cfg
        self.frame_idx += 1
        dets = np.asarray(detections, dtype=float).reshape(-1, 6)

        for t in self.tracks:
            t.predict(self.kf)

        conf = dets[:, 4]
        hi = np.where(conf >= cfg.high_thresh)[0].tolist()
        lo = np.where((conf >= cfg.low_thresh) & (conf < cfg.high_thresh))[0].tolist()
        confirmed = [i for i, t in enumerate(self.tracks) if t.state == TrackState.CONFIRMED]
        tentative = [i for i, t in enumerate(self.tracks) if t.state == TrackState.TENTATIVE]

        # Stage 1: confirmed tracks (visible or coasting) vs high-confidence dets
        m1, un_tracks, un_hi = self._match(confirmed, hi, dets, cfg.min_iou_first)
        # Stage 2: tracks seen last frame vs low-confidence dets
        recent = [i for i in un_tracks if self.tracks[i].time_since_update == 1]
        m2, _, _ = self._match(recent, lo, dets, cfg.min_iou_second)
        # Stage 3: tentative tracks vs remaining high-confidence dets
        m3, un_tent, un_hi = self._match(tentative, un_hi, dets, cfg.min_iou_tentative)

        for ti, di in m1 + m2 + m3:
            self._apply_match(self.tracks[ti], dets[di])

        # unmatched tentative tracks die immediately (likely false positives)
        dead_tentative = set(un_tent)
        # unmatched confirmed tracks: log first miss, delete if coasting too long
        survivors = []
        for i, t in enumerate(self.tracks):
            if i in dead_tentative:
                continue
            if t.state == TrackState.CONFIRMED and t.time_since_update >= 1:
                if t.time_since_update == 1:
                    self._log("lost", t, box=t.last_box)
                if t.time_since_update > cfg.max_age:
                    self._log("deleted", t, box=t.last_box,
                              last_seen=t.last_seen_frame)
                    continue
            survivors.append(t)
        self.tracks = survivors

        # births
        for di in un_hi:
            t = Track(dets[di, :4], dets[di, 4], dets[di, 5], self.kf, self.frame_idx)
            if self.frame_idx == 1:       # nothing to confirm against on frame 1
                self._confirm(t)
            self.tracks.append(t)

        return self._results()

    # ----------------------------------------------------------------- helpers
    def _match(self, track_idx, det_idx, dets, min_iou):
        if not track_idx or not det_idx:
            return [], list(track_idx), list(det_idx)
        cfg = self.cfg
        d_boxes = dets[det_idx, :4]
        plain = np.stack([self.tracks[i].box for i in track_idx])
        wide = np.stack([self.tracks[i].search_box(cfg.lost_box_growth) for i in track_idx])
        # Best of two views. The plain predicted box wins when the prediction is
        # good; the widened box only helps when the prediction has drifted. Using the
        # widened box ALONE is a bug: it differs in size from the vehicle, so IoU
        # with a well-placed detection falls below the threshold on long gaps.
        cost = 1.0 - np.maximum(iou_matrix(plain, d_boxes), iou_matrix(wide, d_boxes))
        if cfg.use_mahalanobis_gate:
            d_xyah = tlbr_to_xyah(d_boxes)
            for r, ti in enumerate(track_idx):
                t = self.tracks[ti]
                d2 = self.kf.gating_distance(t.mean, t.cov, d_xyah)
                cost[r, d2 > cfg.mahalanobis_thresh] = 1.0   # > max_cost -> forbidden
        pairs, ur, uc = associate(cost, 1.0 - min_iou)
        return ([(track_idx[r], det_idx[c]) for r, c in pairs],
                [track_idx[r] for r in ur], [det_idx[c] for c in uc])

    def _apply_match(self, track: Track, det: np.ndarray):
        track.update(self.kf, det[:4], det[4], det[5], self.frame_idx)
        if track.state == TrackState.TENTATIVE and track.hits >= self.cfg.min_hits:
            self._confirm(track)
        elif track.state == TrackState.CONFIRMED and track.gap_before_update > 0:
            self._log("recovered", track, gap=track.gap_before_update, box=track.last_box)

    def _confirm(self, track: Track):
        track.state = TrackState.CONFIRMED
        track.track_id = self._next_id
        self._next_id += 1
        self._log("born", track, box=track.last_box)

    def _log(self, kind: str, track: Track, **extra):
        ev = {"frame": self.frame_idx, "type": kind, "id": track.track_id}
        for k, v in extra.items():
            ev[k] = v.tolist() if isinstance(v, np.ndarray) else v
        self.events.append(ev)

    def _results(self) -> List[TrackResult]:
        """Confirmed tracks this frame. ``matched=False`` marks coasting tracks
        whose box is a pure prediction; callers decide whether to display them.
        The box is the Kalman-filtered estimate (smoother than the raw detection)."""
        return [TrackResult(t.track_id, t.box, t.conf, t.cls, t.time_since_update == 0)
                for t in self.tracks if t.state == TrackState.CONFIRMED]
