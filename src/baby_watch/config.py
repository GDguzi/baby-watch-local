"""Configuration and timezone helpers for baby_watch."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from typing import Optional
from zoneinfo import ZoneInfo

BJ_TZ = ZoneInfo("Asia/Shanghai")


def now_bj() -> datetime:
    return datetime.now(BJ_TZ)


def now_bj_iso() -> str:
    return now_bj().isoformat(timespec="seconds")


@dataclass
class WatchConfig:
    camera_host: str = os.getenv("BABY_WATCH_CAMERA_HOST", "198.51.100.10")
    camera_port: int = 554
    code_file: str = "~/.config/baby-watch/camera_code.txt"
    sub_stream_path: str = "/h264/ch1/sub/av_stream"
    main_stream_path: str = "/h264/ch1/main/av_stream"

    # Sampling & ROI (normalized x1, y1, x2, y2 in [0, 1]; None = full frame)
    sample_interval_sec: float = 1.5
    roi: Optional[tuple[float, float, float, float]] = None

    # Lightweight detector thresholds
    cover_luma_threshold: float = 18.0
    cover_std_threshold: float = 7.0
    cover_alert_sec: float = 8.0

    face_missing_alert_sec: float = 25.0
    occupancy_hold_sec: float = 180.0
    motion_active_threshold: float = 3.5
    high_motion_threshold: float = 24.0
    high_motion_alert_sec: float = 12.0

    # Lightweight audio thresholds (dBFS: -90 quiet .. 0 max)
    audio_enabled: bool = True
    audio_window_sec: float = 2.0
    cry_rms_db_threshold: float = -26.0
    cry_band_ratio_threshold: float = 0.50
    cry_alert_sec: float = 10.0
    loud_peak_db_threshold: float = -5.0
    loud_delta_db_threshold: float = 24.0
    cough_peak_db_threshold: float = -12.0
    cough_delta_db_threshold: float = 20.0
    cough_burst_window_sec: float = 12.0
    cough_burst_count: int = 4

    # Alerting & cooldown
    alert_cooldown_sec: float = 180.0
    local_sound_enabled: bool = True
    bark_url_file: str = "~/.config/baby-watch/bark_primary.txt"
    camera_speaker_enabled: bool = False  # Off by default to avoid startling sleeping baby

    # Optional local VLM second-stage reviewer (never blocks primary alert)
    vlm_enabled: bool = True
    vlm_model_id: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    vlm_interval_sec: float = 30.0
    alert_on_supine: bool = True  # Early-month care rule: side=OK, supine=alert, prone/cover=critical
    vlm_endpoint: Optional[str] = None
    vlm_timeout_sec: float = 15.0

    # Runtime state & logs (text-only, never stores frames or credentials)
    status_file: str = "~/.cache/baby_watch/status.json"
    log_file: str = "~/.cache/baby_watch/events.jsonl"
    timeline_file: str = "~/.cache/baby_watch/vlm_timeline.jsonl"
    alert_toggle_file: str = "~/.cache/baby_watch/alert_enabled.json"
    status_http_port: int = 8765
    lan_dashboard_base: str = os.getenv("BABY_WATCH_DASHBOARD_BASE", "http://127.0.0.1:8765")

    def expanded_code_file(self) -> str:
        return os.path.expanduser(self.code_file)

    def expanded_bark_file(self) -> str:
        return os.path.expanduser(self.bark_url_file)

    def expanded_status_file(self) -> str:
        return os.path.expanduser(self.status_file)

    def expanded_log_file(self) -> str:
        return os.path.expanduser(self.log_file)

    def expanded_timeline_file(self) -> str:
        return os.path.expanduser(self.timeline_file)

    def expanded_alert_toggle_file(self) -> str:
        return os.path.expanduser(self.alert_toggle_file)

    @classmethod
    def load(cls, path: Optional[str] = None) -> "WatchConfig":
        if not path:
            return cls()
        full = os.path.expanduser(path)
        if not os.path.exists(full):
            return cls()
        data = json.loads(open(full, "r", encoding="utf-8").read())
        if "roi" in data and isinstance(data["roi"], list) and len(data["roi"]) == 4:
            data["roi"] = tuple(float(v) for v in data["roi"])
        valid = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in data.items() if k in valid}
        return cls(**filtered)

    def to_safe_dict(self) -> dict:
        return asdict(self)
