"""SCRFD with grouped score, distance and five-landmark ONNX outputs."""

from functools import lru_cache
from typing import Any

import cv2
import numpy as np

from faceguard.core.interfaces import Face
from faceguard.models.detection._runtime import load_session


def preprocess_scrfd(
    frame: np.ndarray, input_size: tuple[int, int] | list[int]
) -> tuple[np.ndarray, float]:
    w, h = input_size
    height, width = frame.shape[:2]
    ratio = height / width
    if ratio > h / w:
        nh, nw = h, max(1, int(h / ratio))
    else:
        nh, nw = max(1, int(w * ratio)), w
    canvas = np.zeros((h, w, 3), np.uint8)
    canvas[:nh, :nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR)
    rgb = (canvas[:, :, ::-1].astype(np.float32) - 127.5) / 128.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None]), nh / height


@lru_cache(maxsize=32)
def _centers(h: int, w: int, stride: int, anchors: int) -> np.ndarray:
    grid = np.stack(np.mgrid[:h, :w][::-1], axis=-1).astype(np.float32) * stride
    return np.repeat(grid.reshape(-1, 2), anchors, axis=0)


def nms(boxes: np.ndarray, scores: np.ndarray, threshold: float) -> list[int]:
    """Greedy non-maximum suppression in continuous pixel coordinates."""
    order = np.argsort(-scores, kind="stable")
    areas = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    keep = []
    while order.size:
        i, rest = int(order[0]), order[1:]
        keep.append(i)
        lo = np.maximum(boxes[i, :2], boxes[rest, :2])
        hi = np.minimum(boxes[i, 2:], boxes[rest, 2:])
        inter = np.prod(np.maximum(hi - lo, 0), axis=1)
        iou = inter / (areas[i] + areas[rest] - inter)
        order = rest[iou <= threshold]
    return keep


def _layout(count: int) -> tuple[tuple[int, ...], int]:
    if count == 9:
        return (8, 16, 32), 2
    if count == 15:
        return (8, 16, 32, 64, 128), 1
    raise ValueError("SCRFD requires five landmarks (9 or 15 grouped outputs)")


def decode_scrfd_outputs(
    outputs: list[np.ndarray],
    input_size: tuple[int, int] | list[int],
    det_scale: float,
    frame_shape: tuple[int, ...],
    score_thresh: float,
    nms_thresh: float,
    max_faces: int = 0,
) -> list[Face]:
    strides, anchors = _layout(len(outputs))
    levels = len(strides)
    w, h = input_size
    candidates = []
    for i, stride in enumerate(strides):
        centers = _centers(h // stride, w // stride, stride, anchors)
        scores = outputs[i].reshape(-1)
        boxes = outputs[i + levels]
        points = outputs[i + 2 * levels]
        if (
            scores.size != len(centers)
            or boxes.shape[-1] != 4
            or points.shape[-1] != 10
            or boxes.size != 4 * scores.size
            or points.size != 10 * scores.size
        ):
            raise ValueError(f"Incompatible SCRFD outputs for stride {stride}")
        pos = np.flatnonzero((scores >= score_thresh) & (scores <= 1))
        if not pos.size:
            continue
        xy = centers[pos]
        dist = boxes.reshape(-1, 4)[pos] * stride
        bbox = np.hstack((xy - dist[:, :2], xy + dist[:, 2:])) / det_scale
        kps = (xy[:, None, :] + points.reshape(-1, 5, 2)[pos] * stride) / det_scale
        candidates.append((bbox, kps, scores[pos]))
    if not candidates:
        return []
    boxes, points, scores = (
        np.concatenate(group).astype(np.float32, copy=False)
        for group in zip(*candidates, strict=True)
    )
    height, width = frame_shape[:2]
    valid = np.isfinite(boxes).all(axis=1) & np.isfinite(points).all(axis=(1, 2))
    boxes[:, 0::2] = boxes[:, 0::2].clip(0, width)
    boxes[:, 1::2] = boxes[:, 1::2].clip(0, height)
    valid &= (boxes[:, 2:] > boxes[:, :2]).all(axis=1)
    boxes, points, scores = boxes[valid], points[valid], scores[valid]
    keep = nms(boxes, scores, nms_thresh)
    return [Face(boxes[i], points[i], float(scores[i])) for i in keep[: max_faces or None]]


class ScrfdDetector:
    def __init__(
        self,
        weights: str = "",
        input_size: tuple[int, int] | list[int] = (640, 640),
        score_thresh: float = 0.5,
        nms_thresh: float = 0.4,
        max_faces: int = 0,
        providers: list[str] | None = None,
        session: Any = None,
    ) -> None:
        if session is None:
            session, self.version = load_session(weights, providers)
        else:
            self.version = "scrfd-mock"
        strides, _ = _layout(len(session.get_outputs()))
        if len(input_size) != 2 or any(x <= 0 or x % strides[-1] for x in input_size):
            raise ValueError(f"SCRFD input dimensions must be positive multiples of {strides[-1]}")
        if max_faces < 0 or not (0 <= score_thresh <= 1 and 0 <= nms_thresh <= 1):
            raise ValueError("Invalid face limit or threshold")
        self.session = session
        self.input_name = session.get_inputs()[0].name
        self.input_size = input_size
        self.score_thresh = score_thresh
        self.nms_thresh = nms_thresh
        self.max_faces = max_faces

    def detect(self, frame: np.ndarray) -> list[Face]:
        blob, scale = preprocess_scrfd(frame, self.input_size)
        outputs = self.session.run(None, {self.input_name: blob})
        return decode_scrfd_outputs(
            outputs,
            self.input_size,
            scale,
            frame.shape,
            self.score_thresh,
            self.nms_thresh,
            self.max_faces,
        )
