"""End-to-end pipeline: video in -> detect -> track -> annotated video + logs out."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from collections import defaultdict, deque
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np

from .tracker import Tracker, TrackerConfig
from .visualize import color_for_id, draw_hud, draw_track, draw_trail


def _reencode_h264(src: Path, dst: Path) -> bool:
    """OpenCV writes MPEG-4 Part 2 ('mp4v'), which browsers and many players can't
    show. Re-encode to H.264 with ffmpeg when it is installed."""
    if shutil.which("ffmpeg") is None:
        return False
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-i", str(src), "-c:v", "libx264",
           "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(dst)]
    return subprocess.run(cmd).returncode == 0


def run_pipeline(input_path: str, output_path: str,
                 detector: Callable[[np.ndarray], np.ndarray],
                 tracker_cfg: Optional[TrackerConfig] = None,
                 *, max_age_seconds: Optional[float] = 1.0,
                 show_predicted: bool = True, trail_len: int = 40,
                 max_frames: Optional[int] = None,
                 save_txt: Optional[str] = None, save_events: Optional[str] = None,
                 log_every: int = 50) -> dict:
    cap = cv2.VideoCapture(str(input_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open video: {input_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None

    cfg = tracker_cfg or TrackerConfig()
    if max_age_seconds is not None:          # make the occlusion tolerance fps-independent
        cfg.max_age = max(1, int(round(max_age_seconds * fps)))
    tracker = Tracker(cfg)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="mot_"))
    raw_path = tmp_dir / "raw.mp4"
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    scale = max(0.6, H / 1080.0)             # keep text/lines legible at any resolution
    trails = defaultdict(lambda: deque(maxlen=trail_len))
    txt_rows = []
    seen_ids = set()
    frame_no = 0

    while True:
        ok, frame = cap.read()
        if not ok or (max_frames and frame_no >= max_frames):
            break
        frame_no += 1
        results = tracker.update(detector(frame))

        n_visible = 0
        for r in results:
            seen_ids.add(r.track_id)
            if r.matched:
                n_visible += 1
                x1, y1, x2, y2 = r.box
                trails[r.track_id].append((int(round((x1 + x2) / 2)), int(round(y2))))
                w, h = x2 - x1, y2 - y1
                txt_rows.append(f"{frame_no},{r.track_id},{x1:.2f},{y1:.2f},{w:.2f},{h:.2f},"
                                f"{r.conf:.3f},-1,-1,-1")
        for r in results:                    # trails first, so boxes/labels sit on top
            if r.matched or show_predicted:
                draw_trail(frame, list(trails[r.track_id]), color_for_id(r.track_id), scale)
        for r in results:
            if r.matched or show_predicted:
                draw_track(frame, r, scale)
        draw_hud(frame, f"frame {frame_no}  tracked {n_visible}  unique IDs {len(seen_ids)}", scale)
        writer.write(frame)

        if log_every and frame_no % log_every == 0:
            tot = f"/{n_total}" if n_total else ""
            print(f"  frame {frame_no}{tot}  active tracks: {n_visible}")

    cap.release()
    writer.release()

    if not _reencode_h264(raw_path, out_path):
        shutil.copy(raw_path, out_path)
        print("  note: ffmpeg not found - output is mp4v (may not play in browsers).")
    shutil.rmtree(tmp_dir, ignore_errors=True)

    if save_txt:                              # MOTChallenge format: frame,id,x,y,w,h,conf,-1,-1,-1
        Path(save_txt).parent.mkdir(parents=True, exist_ok=True)
        Path(save_txt).write_text("\n".join(txt_rows) + ("\n" if txt_rows else ""))
    meta = {"input": str(input_path), "fps": fps, "width": W, "height": H,
            "frames": frame_no, "max_age": cfg.max_age, "unique_ids": len(seen_ids)}
    if save_events:
        Path(save_events).parent.mkdir(parents=True, exist_ok=True)
        Path(save_events).write_text(json.dumps({"meta": meta, "events": tracker.events}, indent=1))
    return meta
