"""In-memory RTSP frame grabber (LAN only, zero frame files written to disk)."""
from __future__ import annotations

import os
import shutil
import subprocess
from typing import Optional

import cv2
import numpy as np

from .config import WatchConfig


def mask_secret(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "***")


class RtspFrameGrabber:
    """Grabs single frames directly into RAM via ffmpeg stdout pipe."""

    def __init__(self, cfg: WatchConfig):
        self.cfg = cfg
        self._ffmpeg = shutil.which("ffmpeg")
        if not self._ffmpeg:
            raise RuntimeError("ffmpeg not found in PATH")
        self._secret = self._load_code()

    def _load_code(self) -> str:
        path = self.cfg.expanded_code_file()
        if not os.path.exists(path):
            raise FileNotFoundError(f"Verification code file not found: {path}")
        code = open(path, "r", encoding="utf-8").read().strip()
        if not code:
            raise ValueError(f"Verification code file is empty: {path}")
        return code

    def _build_url(self, stream: str) -> str:
        path = self.cfg.sub_stream_path if stream == "sub" else self.cfg.main_stream_path
        return f"rtsp://admin:{self._secret}@{self.cfg.camera_host}:{self.cfg.camera_port}{path}"

    def grab_frame(self, stream: str = "sub", timeout_sec: float = 10.0) -> tuple[Optional[np.ndarray], str]:
        """Returns (BGR numpy array or None, masked error message)."""
        url = self._build_url(stream)
        cmd = [
            self._ffmpeg,
            "-v",
            "error",
            "-rtsp_transport",
            "tcp",
            "-i",
            url,
            "-frames:v",
            "1",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-q:v",
            "3",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                timeout=timeout_sec,
            )
        except subprocess.TimeoutExpired:
            return None, f"rtsp grab timeout ({stream})"
        except Exception as exc:
            return None, mask_secret(str(exc), self._secret)

        if proc.returncode != 0 or not proc.stdout:
            err = mask_secret(proc.stderr.decode("utf-8", errors="replace"), self._secret).strip()
            return None, err[:240] or f"ffmpeg exit {proc.returncode}"

        buf = np.frombuffer(proc.stdout, dtype=np.uint8)
        frame = cv2.imdecode(buf, cv2.IMREAD_COLOR)
        if frame is None:
            return None, "failed to decode frame bytes"
        return frame, ""
