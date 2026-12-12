"""Lightweight local baby-watch detector with debounced state machine."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

from .config import WatchConfig, now_bj_iso


@dataclass
class FrameMetrics:
    ts_bj: str
    luma_mean: float
    luma_std: float
    motion_score: float
    face_count: int
    occupied: bool
    cover_duration_sec: float
    face_missing_sec: float
    high_motion_sec: float

    def to_dict(self) -> dict:
        return {
            "ts_bj": self.ts_bj,
            "luma_mean": round(self.luma_mean, 2),
            "luma_std": round(self.luma_std, 2),
            "motion_score": round(self.motion_score, 2),
            "face_count": self.face_count,
            "occupied": self.occupied,
            "cover_duration_sec": round(self.cover_duration_sec, 1),
            "face_missing_sec": round(self.face_missing_sec, 1),
            "high_motion_sec": round(self.high_motion_sec, 1),
        }


@dataclass
class AlertEvent:
    alert_type: str
    severity: str
    title: str
    message: str
    ts_bj: str
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "alert_type": self.alert_type,
            "severity": self.severity,
            "title": self.title,
            "message": self.message,
            "ts_bj": self.ts_bj,
            "metrics": self.metrics,
        }


def crop_roi(frame: np.ndarray, roi: Optional[tuple[float, float, float, float]]) -> np.ndarray:
    if not roi:
        return frame
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = roi
    ix1 = max(0, min(w - 1, int(w * x1)))
    iy1 = max(0, min(h - 1, int(h * y1)))
    ix2 = max(ix1 + 1, min(w, int(w * x2)))
    iy2 = max(iy1 + 1, min(h, int(h * y2)))
    return frame[iy1:iy2, ix1:ix2]


class BabyWatchDetector:
    """CPU-only lightweight detector using grayscale luma, motion diff, and YuNet (FaceDetectorYN) / Haar fallback."""

    def __init__(
        self,
        cfg: WatchConfig,
        use_cascade: bool = True,
        yunet_model_path: Optional[str] = None,
    ):
        self.cfg = cfg
        self._yunet = None
        self._face_cascade = None

        if use_cascade:
            # Prefer OpenCV FaceDetectorYN (YuNet: works on OpenCV 4.x & 5.x, outputs mouth/nose landmarks)
            candidates = []
            if yunet_model_path:
                candidates.append(yunet_model_path)
            pkg_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
            candidates.append(os.path.join(pkg_root, "模型", "face_detection_yunet_2023mar.onnx"))
            candidates.append(os.path.expanduser("~/项目/宝宝看护本地监控/模型/face_detection_yunet_2023mar.onnx"))

            if hasattr(cv2, "FaceDetectorYN"):
                for p in candidates:
                    if os.path.exists(p) and os.path.getsize(p) > 50_000:
                        try:
                            self._yunet = cv2.FaceDetectorYN.create(p, "", (320, 180), 0.55, 0.3, 50)
                            break
                        except Exception:
                            self._yunet = None

            if self._yunet is None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
                cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
                clf = cv2.CascadeClassifier(cascade_path)
                if not clf.empty():
                    self._face_cascade = clf

        self._prev_gray: Optional[np.ndarray] = None
        self._last_ts: Optional[float] = None
        self._last_occupied_ts: Optional[float] = None
        self._cover_sec: float = 0.0
        self._face_missing_sec: float = 0.0
        self._high_motion_sec: float = 0.0
        self._last_alert_ts: dict[str, float] = {}

    def _detect_faces(self, bgr: np.ndarray, gray: np.ndarray) -> int:
        if self._yunet is not None:
            h, w = bgr.shape[:2]
            self._yunet.setInputSize((w, h))
            _, faces = self._yunet.detect(bgr)
            return 0 if faces is None else int(len(faces))
        if self._face_cascade is not None:
            eq = cv2.equalizeHist(gray)
            faces = self._face_cascade.detectMultiScale(
                eq,
                scaleFactor=1.15,
                minNeighbors=4,
                minSize=(28, 28),
            )
            return 0 if faces is None else len(faces)
        return 0

    def _can_fire(self, alert_type: str, now_mono: float) -> bool:
        prev = self._last_alert_ts.get(alert_type)
        if prev is None:
            return True
        return (now_mono - prev) >= self.cfg.alert_cooldown_sec

    def _mark_fired(self, alert_type: str, now_mono: float) -> None:
        self._last_alert_ts[alert_type] = now_mono

    def process_frame(
        self,
        frame: np.ndarray,
        now_mono: float,
        face_count_override: Optional[int] = None,
    ) -> tuple[FrameMetrics, list[AlertEvent]]:
        dt = 0.0 if self._last_ts is None else max(0.0, min(10.0, now_mono - self._last_ts))
        self._last_ts = now_mono

        sub = crop_roi(frame, self.cfg.roi)
        if sub.ndim == 3:
            bgr = sub
            gray = cv2.cvtColor(sub, cv2.COLOR_BGR2GRAY)
        else:
            gray = sub
            bgr = cv2.cvtColor(sub, cv2.COLOR_GRAY2BGR)

        # Normalize size for stable motion score across resolutions
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)
        luma_mean = float(np.mean(small))
        luma_std = float(np.std(small))

        if self._prev_gray is None or self._prev_gray.shape != small.shape:
            motion_score = 0.0
        else:
            diff = cv2.absdiff(small, self._prev_gray)
            motion_score = float(np.mean(diff))
        self._prev_gray = small

        face_count = face_count_override if face_count_override is not None else self._detect_faces(bgr, gray)

        # Update occupancy (seen face or meaningful motion within hold window)
        if face_count > 0 or motion_score >= self.cfg.motion_active_threshold:
            self._last_occupied_ts = now_mono
        occupied = (
            self._last_occupied_ts is not None
            and (now_mono - self._last_occupied_ts) <= self.cfg.occupancy_hold_sec
        )

        # 1. Severe cover / dark occlusion
        if luma_mean < self.cfg.cover_luma_threshold and luma_std < self.cfg.cover_std_threshold:
            self._cover_sec += dt
        else:
            self._cover_sec = 0.0

        # 2. Face/mouth-nose not visible while crib is occupied
        if occupied and face_count == 0:
            self._face_missing_sec += dt
        else:
            self._face_missing_sec = 0.0

        # 3. Sustained high motion (possible struggle/distress)
        if motion_score >= self.cfg.high_motion_threshold:
            self._high_motion_sec += dt
        else:
            self._high_motion_sec = 0.0

        ts_bj = now_bj_iso()
        metrics = FrameMetrics(
            ts_bj=ts_bj,
            luma_mean=luma_mean,
            luma_std=luma_std,
            motion_score=motion_score,
            face_count=face_count,
            occupied=occupied,
            cover_duration_sec=self._cover_sec,
            face_missing_sec=self._face_missing_sec,
            high_motion_sec=self._high_motion_sec,
        )

        alerts: list[AlertEvent] = []
        if self._cover_sec >= self.cfg.cover_alert_sec and self._can_fire("COVER_OCCLUDED", now_mono):
            self._mark_fired("COVER_OCCLUDED", now_mono)
            alerts.append(
                AlertEvent(
                    alert_type="COVER_OCCLUDED",
                    severity="critical",
                    title="宝宝看护告警：画面异常遮挡",
                    message=f"婴儿床画面连续 {int(self._cover_sec)} 秒几乎全黑/被遮挡，请立即查看。",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        if self._face_missing_sec >= self.cfg.face_missing_alert_sec and self._can_fire("FACE_NOT_VISIBLE", now_mono):
            self._mark_fired("FACE_NOT_VISIBLE", now_mono)
            alerts.append(
                AlertEvent(
                    alert_type="FACE_NOT_VISIBLE",
                    severity="high",
                    title="宝宝看护提醒：持续未见正脸",
                    message=f"床内有动静但连续 {int(self._face_missing_sec)} 秒未检测到正脸/口鼻，请确认是否趴睡或蒙被。",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        if self._high_motion_sec >= self.cfg.high_motion_alert_sec and self._can_fire("HIGH_MOTION", now_mono):
            self._mark_fired("HIGH_MOTION", now_mono)
            alerts.append(
                AlertEvent(
                    alert_type="HIGH_MOTION",
                    severity="warning",
                    title="宝宝看护提醒：持续大幅动作",
                    message=f"婴儿床连续 {int(self._high_motion_sec)} 秒检测到大幅动作，请查看宝宝状态。",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        return metrics, alerts
