"""YOLO segmentation detector for SAMURAI."""

from __future__ import annotations

import os
from dataclasses import dataclass
from math import ceil
from pickle import UnpicklingError
from typing import Any
from zipfile import is_zipfile

import cv2
import numpy as np

from app import config as app_config
from app.inference import models_dir


@dataclass(frozen=True, slots=True)
class Detection:
    bbox: tuple[int, int, int, int]
    score: float
    polygon: list[tuple[int, int]] | None


class PolygonMask:
    """Rasterized contour cropped to its bounds in frame coordinates."""

    def __init__(self, polygon):
        self.area = 0
        if polygon is not None and len(polygon):
            points = np.asarray(polygon, np.int32)
            self.x, self.y, w, h = cv2.boundingRect(points)
            self.pixels = np.zeros((h, w), np.uint8)
            cv2.fillPoly(self.pixels, [points - np.array([self.x, self.y], np.int32)], 1)
            self.area = cv2.countNonZero(self.pixels)

    def intersection_area(self, pixels: np.ndarray, origin_x: int = 0, origin_y: int = 0) -> int:
        if not self.area:
            return 0
        x, y = max(self.x, origin_x), max(self.y, origin_y)
        right = min(self.x + self.pixels.shape[1], origin_x + pixels.shape[1])
        bottom = min(self.y + self.pixels.shape[0], origin_y + pixels.shape[0])
        if right <= x or bottom <= y:
            return 0
        a = self.pixels[y-self.y:bottom-self.y, x-self.x:right-self.x]
        b = pixels[y-origin_y:bottom-origin_y, x-origin_x:right-origin_x]
        return cv2.countNonZero(a & b)

    def iou(self, other):
        if not other.area:
            return 0.0
        intersection = self.intersection_area(other.pixels, other.x, other.y)
        return intersection / (self.area + other.area - intersection) if intersection else 0.0


def _to_numpy(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def mask_polygon(mask: Any) -> list[tuple[int, int]] | None:
    """Binary mask → largest external contour in request-frame coordinates."""
    array = np.squeeze(_to_numpy(mask))
    if array.ndim != 2:
        return None
    binary = (array > 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 3:
        return None
    return [(int(x), int(y)) for x, y in contour]


def _load_yolo_model(model_path: str) -> Any:
    import torch
    from ultralytics import YOLO

    try:
        return YOLO(model_path)
    except (EOFError, UnpicklingError, RuntimeError) as exc:
        message = str(exc).lower()
        if isinstance(exc, torch.cuda.OutOfMemoryError) or (
            "out of memory" in message and ("cuda" in message or "gpu" in message)
        ):
            raise
        # 공식 가중치는 ZIP이다. 다운로드가 끊겨 끝부분이 없는 파일만 다시 받는다.
        # 직접 넣은 가중치(DETECTOR_WEIGHTS)는 다시 받을 수 없으므로 지우지 않는다.
        if (
            not os.path.isfile(model_path)
            or is_zipfile(model_path)
            or not models_dir.is_preset(os.path.basename(model_path))
        ):
            raise
        app_config.logger.warning("Retrying incomplete preset download: %s", model_path)
        os.unlink(model_path)
    return YOLO(model_path)


def _auto_device(requested: str) -> str:
    if requested:
        return requested
    if app_config.TRACKER_DEVICE:
        return app_config.TRACKER_DEVICE
    import torch

    return "cuda:0" if torch.cuda.is_available() else "cpu"


class YoloSegDetector:
    def __init__(
        self,
        model_name: str,
        device: str = "",
        conf: float | None = None,
        imgsz: int | None = None,
    ) -> None:
        model_path = models_dir.resolve_model_path(model_name)
        self.device = _auto_device(str(device or ""))
        self.conf = float(conf if conf is not None else app_config.DETECTOR_CONF)
        requested_size = int(imgsz or app_config.TRACKER_INPUT_SIZE)
        # All allowlisted YOLO26 segmentation models have a maximum stride of 32.
        self.imgsz = ceil(requested_size / 32) * 32
        self.model = _load_yolo_model(model_path)

    def detect(self, frame_bgr: np.ndarray) -> list[Detection]:
        results = self.model.predict(
            frame_bgr,
            classes=[0],
            conf=self.conf,
            device=self.device,
            half=self.device.startswith("cuda"),
            imgsz=self.imgsz,
            retina_masks=True,
            verbose=False,
        )
        if not results:
            return []
        result = results[0]
        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return []

        xyxy = _to_numpy(getattr(boxes, "xyxy", [])).reshape(-1, 4)
        scores = _to_numpy(getattr(boxes, "conf", [])).reshape(-1)
        classes = _to_numpy(getattr(boxes, "cls", [])).reshape(-1)
        count = min(len(xyxy), len(scores), len(classes))
        masks = getattr(result, "masks", None)
        mask_values = _to_numpy(getattr(masks, "data", [])) if masks is not None else np.empty(0)
        if mask_values.ndim == 2:
            mask_values = mask_values[None, ...]

        detections: list[Detection] = []
        for index in range(count):
            if int(classes[index]) != 0:
                continue
            polygon = None
            if mask_values.ndim == 3 and index < len(mask_values):
                mask = mask_values[index]
                if mask.shape != frame_bgr.shape[:2]:
                    mask = cv2.resize(
                        mask.astype(np.uint8),
                        (frame_bgr.shape[1], frame_bgr.shape[0]),
                        interpolation=cv2.INTER_NEAREST,
                    )
                polygon = mask_polygon(mask)
            detections.append(
                Detection(
                    bbox=tuple(
                        int(round(float(value))) for value in xyxy[index]
                    ),
                    score=float(scores[index]),
                    polygon=polygon,
                )
            )
        return detections
