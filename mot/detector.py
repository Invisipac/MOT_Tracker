"""Vehicle detector: thin wrapper around a pre-trained YOLOv8 model (Ultralytics).

Any callable ``frame (BGR ndarray) -> (N, 6) array [x1, y1, x2, y2, conf, cls]``
can be plugged into the pipeline, so swapping YOLOv9/v10/RT-DETR (or a fake
detector in tests) only means writing another small class like this one.

Design note: the detector is run with a LOW confidence threshold (0.1) on
purpose. Thresholding is the tracker's job - it uses high-confidence boxes to
start/associate tracks and low-confidence boxes only to keep existing tracks
alive through partial occlusion.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# COCO class ids -> names for road vehicles
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def _available():
    """(cuda_ok, mps_ok). Torch is imported lazily so the tracker/tests work without it."""
    try:
        import torch
    except ImportError:
        return False, False
    mps = getattr(torch.backends, "mps", None)
    return torch.cuda.is_available(), bool(mps and mps.is_available())


def resolve_device(requested: Optional[str] = "auto") -> str:
    """'auto' (or None) -> CUDA GPU if present, else Apple MPS, else CPU.
    Anything else ('cpu', '0', 'cuda:1', 'mps') is passed through unchanged."""
    if requested not in (None, "auto"):
        return str(requested)
    cuda, mps = _available()
    return "0" if cuda else "mps" if mps else "cpu"


class YoloVehicleDetector:
    def __init__(self, weights: str = "yolov8m.pt", conf: float = 0.1, nms_iou: float = 0.6,
                 imgsz: int = 1280, device: Optional[str] = "auto",
                 classes: Sequence[int] = tuple(VEHICLE_CLASSES), half: bool = False):
        from ultralytics import YOLO   # lazy import: tests / tracker don't need torch

        self.model = YOLO(weights)
        self.conf, self.nms_iou, self.imgsz = conf, nms_iou, imgsz
        self.device = resolve_device(device)
        self.classes = list(classes)
        on_cuda = self.device not in ("cpu", "mps")
        if half and not on_cuda:
            print(f"  note: --half only applies to CUDA GPUs; ignoring it on '{self.device}'.")
        self.half = half and on_cuda
        print(f"  detector device: {self.device}" + ("  (FP16)" if self.half else ""))
        if self.device == "cpu" and imgsz > 640:
            print("  tip: running on CPU - this will be slow at imgsz "
                  f"{imgsz}. For a quick test try: --weights yolov8n.pt --imgsz 640 --max-frames 150")

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        kwargs = dict(conf=self.conf, iou=self.nms_iou, imgsz=self.imgsz,
                      classes=self.classes, device=self.device, verbose=False)
        if self.half:       # only pass when requested: newer Ultralytics deprecates the argument
            kwargs["half"] = True
        res = self.model.predict(frame, **kwargs)[0]
        if res.boxes is None or len(res.boxes) == 0:
            return np.zeros((0, 6))
        b = res.boxes
        return np.concatenate([b.xyxy.cpu().numpy(),
                               b.conf.cpu().numpy()[:, None],
                               b.cls.cpu().numpy()[:, None]], axis=1).astype(float)
