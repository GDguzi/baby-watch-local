"""In-memory RTSP audio analyzer for crying and sudden loud noise (zero audio files saved)."""
from __future__ import annotations

import math
import shutil
import subprocess
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import WatchConfig, now_bj_iso
from .detector import AlertEvent
from .stream import mask_secret


@dataclass
class AudioMetrics:
    ts_bj: str
    rms_db: float
    peak_db: float
    cry_band_ratio: float
    baseline_db: float
    cry_duration_sec: float

    def to_dict(self) -> dict:
        return {
            "ts_bj": self.ts_bj,
            "rms_db": round(self.rms_db, 1),
            "peak_db": round(self.peak_db, 1),
            "cry_band_ratio": round(self.cry_band_ratio, 3),
            "baseline_db": round(self.baseline_db, 1),
            "cry_duration_sec": round(self.cry_duration_sec, 1),
        }


def analyze_pcm16(samples: np.ndarray, sample_rate: int = 16000) -> tuple[float, float, float]:
    """Returns (rms_db, peak_db, cry_band_ratio[350Hz..2800Hz])."""
    if samples.size == 0:
        return -90.0, -90.0, 0.0
    x = samples.astype(np.float32) / 32768.0
    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    rms_db = 20.0 * math.log10(max(rms, 1e-5))
    peak_db = 20.0 * math.log10(max(peak, 1e-5))

    # Spectral energy ratio in baby-cry primary band (350-2800 Hz) vs total (>60 Hz)
    spec = np.abs(np.fft.rfft(x)) ** 2
    freqs = np.fft.rfftfreq(x.size, d=1.0 / sample_rate)
    total_mask = freqs >= 60.0
    cry_mask = (freqs >= 350.0) & (freqs <= 2800.0)
    total_e = float(np.sum(spec[total_mask]))
    cry_e = float(np.sum(spec[cry_mask]))
    cry_ratio = (cry_e / total_e) if total_e > 1e-12 else 0.0
    return rms_db, peak_db, cry_ratio


class AudioWatchDetector:
    """Detects sustained crying, repeated cough/choking bursts, and sudden loud impact sounds."""

    def __init__(self, cfg: WatchConfig):
        self.cfg = cfg
        self._baseline_db: Optional[float] = None
        self._cry_sec: float = 0.0
        self._burst_times: list[float] = []
        self._last_ts: Optional[float] = None
        self._last_alert_ts: dict[str, float] = {}

    def _can_fire(self, alert_type: str, now_mono: float) -> bool:
        prev = self._last_alert_ts.get(alert_type)
        return prev is None or (now_mono - prev) >= self.cfg.alert_cooldown_sec

    def _mark_fired(self, alert_type: str, now_mono: float) -> None:
        self._last_alert_ts[alert_type] = now_mono

    def process_pcm(
        self,
        samples: np.ndarray,
        now_mono: float,
        sample_rate: int = 16000,
    ) -> tuple[AudioMetrics, list[AlertEvent]]:
        dt = (
            self.cfg.audio_window_sec
            if self._last_ts is None
            else max(0.5, min(10.0, now_mono - self._last_ts))
        )
        self._last_ts = now_mono

        rms_db, peak_db, cry_ratio = analyze_pcm16(samples, sample_rate)
        if self._baseline_db is None:
            self._baseline_db = rms_db
        else:
            # Slow EMA update when not extremely loud so baseline tracks room noise floor
            if rms_db < self.cfg.cry_rms_db_threshold:
                self._baseline_db = 0.85 * self._baseline_db + 0.15 * rms_db

        is_crying_chunk = (
            rms_db >= self.cfg.cry_rms_db_threshold
            and cry_ratio >= self.cfg.cry_band_ratio_threshold
        )
        if is_crying_chunk:
            self._cry_sec += dt
        else:
            self._cry_sec = 0.0

        ts_bj = now_bj_iso()
        metrics = AudioMetrics(
            ts_bj=ts_bj,
            rms_db=rms_db,
            peak_db=peak_db,
            cry_band_ratio=cry_ratio,
            baseline_db=self._baseline_db,
            cry_duration_sec=self._cry_sec,
        )

        alerts: list[AlertEvent] = []
        if is_crying_chunk and self._cry_sec >= self.cfg.cry_alert_sec and self._can_fire("CRYING_DETECTED", now_mono):
            fired_sec = int(self._cry_sec)
            self._mark_fired("CRYING_DETECTED", now_mono)
            self._cry_sec = 0.0
            alerts.append(
                AlertEvent(
                    alert_type="CRYING_DETECTED",
                    severity="high",
                    title="宝宝看护提醒：检测到持续哭闹",
                    message=f"婴儿床持续约 {fired_sec} 秒检测到哭闹声（音量 {rms_db:.0f}dB），请查看宝宝。",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        delta_peak = peak_db - self._baseline_db

        # Track repeated short cough / choking bursts within sliding window
        if (
            peak_db >= self.cfg.cough_peak_db_threshold
            and delta_peak >= self.cfg.cough_delta_db_threshold
            and cry_ratio >= 0.35
        ):
            self._burst_times.append(now_mono)
        cutoff = now_mono - self.cfg.cough_burst_window_sec
        self._burst_times = [t for t in self._burst_times if t >= cutoff]

        if (
            len(self._burst_times) >= self.cfg.cough_burst_count
            and self._can_fire("COUGH_OR_CHOKING_BURST", now_mono)
        ):
            self._mark_fired("COUGH_OR_CHOKING_BURST", now_mono)
            self._burst_times.clear()
            alerts.append(
                AlertEvent(
                    alert_type="COUGH_OR_CHOKING_BURST",
                    severity="critical",
                    title="宝宝看护告警：疑似连续咳嗽或呛咳",
                    message=f"婴儿床短时间内连续检测到 {self.cfg.cough_burst_count} 次突发咳/呛声（峰值 {peak_db:.0f}dB），请立即查看宝宝！",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        if (
            peak_db >= self.cfg.loud_peak_db_threshold
            and delta_peak >= self.cfg.loud_delta_db_threshold
            and self._can_fire("SUDDEN_LOUD_SOUND", now_mono)
        ):
            self._mark_fired("SUDDEN_LOUD_SOUND", now_mono)
            alerts.append(
                AlertEvent(
                    alert_type="SUDDEN_LOUD_SOUND",
                    severity="critical",
                    title="宝宝看护告警：突发巨响/异响",
                    message=f"婴儿床附近检测到突发巨响（峰值 {peak_db:.0f}dB，高于环境 {delta_peak:.0f}dB），请立即确认是否摔床或呛咳。",
                    ts_bj=ts_bj,
                    metrics=metrics.to_dict(),
                )
            )

        return metrics, alerts


class RtspAudioGrabber:
    """Captures short PCM16 mono audio chunks directly into RAM from camera RTSP."""

    def __init__(self, cfg: WatchConfig, secret: str):
        self.cfg = cfg
        self._secret = secret
        self._ffmpeg = shutil.which("ffmpeg")
        if not self._ffmpeg:
            raise RuntimeError("ffmpeg not found in PATH")

    def grab_chunk(self, duration_sec: Optional[float] = None, timeout_sec: float = 10.0) -> tuple[Optional[np.ndarray], str]:
        dur = duration_sec if duration_sec is not None else self.cfg.audio_window_sec
        url = f"rtsp://admin:{self._secret}@{self.cfg.camera_host}:{self.cfg.camera_port}{self.cfg.sub_stream_path}"
        cmd = [
            self._ffmpeg,
            "-v",
            "error",
            "-rtsp_transport",
            "tcp",
            "-i",
            url,
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-t",
            f"{dur:.1f}",
            "pipe:1",
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, timeout=timeout_sec)
        except subprocess.TimeoutExpired:
            return None, "rtsp audio grab timeout"
        except Exception as exc:
            return None, mask_secret(str(exc), self._secret)

        if proc.returncode != 0 or not proc.stdout:
            err = mask_secret(proc.stderr.decode("utf-8", errors="replace"), self._secret).strip()
            return None, err[:240] or f"ffmpeg audio exit {proc.returncode}"

        # Ensure even byte length for int16
        raw = proc.stdout[: len(proc.stdout) - (len(proc.stdout) % 2)]
        samples = np.frombuffer(raw, dtype=np.int16)
        return samples, ""
