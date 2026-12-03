#!/usr/bin/env python3
"""Track vehicles in any video.

    python track.py --input custom_video.mp4
    python track.py --input traffic.mp4 --output out/result.mp4 --weights yolov8l.pt

Outputs (next to --output, same stem):
    <stem>.mp4          annotated video: box + unique, consistent ID per vehicle
    <stem>_tracks.txt   tracks in MOTChallenge format (usable with TrackEval/py-motmetrics)
    <stem>_events.json  born / lost / recovered / deleted log (used by analyze_occlusions.py)
"""
import argparse
from pathlib import Path

from mot import TrackerConfig
from mot.pipeline import run_pipeline


def parse_args():
    p = argparse.ArgumentParser(description="Vehicle multi-object tracking "
                                "(YOLO detections + from-scratch Kalman/Hungarian tracker)")
    p.add_argument("--input", required=True, help="path to any video file OpenCV can read")
    p.add_argument("--output", default=None,
                   help="output mp4 (default: outputs/<input stem>_tracked.mp4)")

    d = p.add_argument_group("detector")
    d.add_argument("--weights", default="yolov8m.pt", help="Ultralytics YOLO weights (auto-downloaded)")
    d.add_argument("--imgsz", type=int, default=1280, help="inference size; larger finds small/far vehicles")
    d.add_argument("--device", default="auto",
                   help="'auto' (default): NVIDIA GPU if available, else Apple MPS, else CPU. "
                        "Or force one: 'cpu', '0' (first GPU), 'cuda:1', 'mps'")
    d.add_argument("--half", action="store_true", help="FP16 inference (NVIDIA GPU only; ignored elsewhere)")

    t = p.add_argument_group("tracker")
    t.add_argument("--high-thresh", type=float, default=0.5, help="confidence for starting/primary matching")
    t.add_argument("--low-thresh", type=float, default=0.1, help="minimum confidence used at all")
    t.add_argument("--min-iou", type=float, default=0.3, help="min IoU for a primary match")
    t.add_argument("--min-hits", type=int, default=3, help="consecutive detections to confirm a track")
    t.add_argument("--max-age-sec", type=float, default=1.0,
                   help="seconds a track may coast without detections before deletion "
                        "(converted to frames using the video's FPS)")
    t.add_argument("--max-age", type=int, default=None, help="override --max-age-sec with an explicit frame count")
    t.add_argument("--mahalanobis-gate", action="store_true", help="also gate matches by Kalman Mahalanobis distance")

    o = p.add_argument_group("output")
    o.add_argument("--hide-predicted", action="store_true", help="do not draw coasting (dashed) tracks")
    o.add_argument("--trail", type=int, default=40, help="trail length in frames (0 = off)")
    o.add_argument("--max-frames", type=int, default=None, help="stop after N frames (quick tests)")
    return p.parse_args()


def main():
    a = parse_args()
    from mot.detector import YoloVehicleDetector

    out = Path(a.output) if a.output else Path("outputs") / f"{Path(a.input).stem}_tracked.mp4"
    stem = out.with_suffix("")
    print(f"Loading detector {a.weights} ...")
    detector = YoloVehicleDetector(a.weights, conf=a.low_thresh, imgsz=a.imgsz,
                                   device=a.device, half=a.half)
    cfg = TrackerConfig(high_thresh=a.high_thresh, low_thresh=a.low_thresh,
                        min_iou_first=a.min_iou, min_hits=a.min_hits,
                        use_mahalanobis_gate=a.mahalanobis_gate)
    if a.max_age is not None:
        cfg.max_age = a.max_age
    meta = run_pipeline(a.input, str(out), detector, cfg,
                        max_age_seconds=None if a.max_age is not None else a.max_age_sec,
                        show_predicted=not a.hide_predicted, trail_len=a.trail,
                        max_frames=a.max_frames,
                        save_txt=f"{stem}_tracks.txt", save_events=f"{stem}_events.json")
    print(f"Done: {meta['frames']} frames, {meta['unique_ids']} unique IDs -> {out}")
    print(f"Next: python analyze_occlusions.py --events {stem}_events.json --video {out}")


if __name__ == "__main__":
    main()
