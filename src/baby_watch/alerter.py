"""Multi-channel alerter: local Mac alarm, Bark text-only critical push, optional camera speaker."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
import urllib.parse
import urllib.request
from typing import Optional

from .config import WatchConfig
from .detector import AlertEvent


class MultiChannelAlerter:
    def __init__(self, cfg: WatchConfig, dry_run: bool = False):
        self.cfg = cfg
        self.dry_run = dry_run

    def is_alert_enabled(self) -> bool:
        if self.dry_run:
            return False
        path = self.cfg.expanded_alert_toggle_file()
        if not os.path.exists(path):
            return False  # Safe default: off until user clicks enable
        try:
            data = json.loads(open(path, "r", encoding="utf-8").read())
            return bool(data.get("enabled", False))
        except Exception:
            return False

    def _load_bark_url(self) -> Optional[str]:
        path = self.cfg.expanded_bark_file()
        if not os.path.exists(path):
            return None
        url = open(path, "r", encoding="utf-8").read().strip().rstrip("/")
        return url if url.startswith(("http://", "https://")) else None

    def _load_bark_mom_url(self) -> Optional[str]:
        """妈妈手机的 Bark 地址，可选；文件不存在就不推给她。"""
        path = os.path.expanduser("~/.config/baby-watch/bark_secondary.txt")
        if not os.path.exists(path):
            return None
        url = open(path, "r", encoding="utf-8").read().strip().rstrip("/")
        return url if url.startswith(("http://", "https://")) else None

    def send(self, event: AlertEvent) -> dict[str, str]:
        """Dispatch alert across enabled channels. Never sends images/video or secrets."""
        results: dict[str, str] = {}

        if self.dry_run:
            results["mode"] = "dry_run_suppressed"
            return results

        if not self.is_alert_enabled():
            results["mode"] = "alerts_muted_by_switch"
            return results

        if self.cfg.local_sound_enabled:
            results["local_sound"] = self._play_local_sound()

        bark_url = self._load_bark_url()
        if bark_url:
            results["bark"] = self._send_bark(bark_url, event)
        else:
            results["bark"] = "skipped_unconfigured"

        mom_url = self._load_bark_mom_url()
        if mom_url and mom_url != bark_url:
            results["bark_mom"] = self._send_bark(mom_url, event)

        if self.cfg.camera_speaker_enabled and event.severity == "critical":
            results["camera_speaker"] = self._play_camera_speaker_tone()
        else:
            results["camera_speaker"] = "disabled_or_non_critical"

        return results

    def _play_local_sound(self) -> str:
        afplay = shutil.which("afplay")
        sound_file = "/System/Library/Sounds/Sosumi.aiff"
        if not afplay or not os.path.exists(sound_file):
            return "unavailable"
        try:
            subprocess.Popen([afplay, sound_file], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return "ok"
        except Exception as exc:
            return f"err:{exc}"

    def _send_bark(self, base_url: str, event: AlertEvent) -> str:
        """Sends critical notification via Bark with LAN-only snapshot URL (image never leaves home LAN)."""
        base_dash = self.cfg.lan_dashboard_base.rstrip("/")
        img_url = f"{base_dash}/alert.jpg?t={int(time.time())}"
        payload = {
            "title": event.title,
            "body": f"{event.message} ({event.ts_bj[11:19]})",
            "level": "critical" if event.severity in ("critical", "high") else "active",
            "volume": 1,
            "group": "看护宝宝",
            "ttl": 600,
            "sound": "alarm",
            "image": img_url,
            "url": f"{base_dash}/",
        }
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            base_url,
            data=data,
            headers={"Content-Type": "application/json; charset=utf-8"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                return f"ok:{resp.status}"
        except Exception as exc:
            # Fallback to GET path format if user configured https://api.day.app/<key>
            try:
                t = urllib.parse.quote(event.title, safe="")
                b = urllib.parse.quote(event.message, safe="")
                q_img = urllib.parse.quote(img_url, safe="")
                q_url = urllib.parse.quote(f"{base_dash}/", safe="")
                url = f"{base_url}/{t}/{b}?level=critical&volume=1&group=%E7%9C%8B%E6%8A%A4%E5%AE%9D%E5%AE%9D&ttl=600&image={q_img}&url={q_url}"
                with urllib.request.urlopen(url, timeout=6) as resp:
                    return f"ok_get:{resp.status}"
            except Exception:
                return f"err:{type(exc).__name__}"

    def _play_camera_speaker_tone(self) -> str:
        """Placeholder guard: RTSP backchannel RTP push requires explicit test/calibration before live use."""
        return "ready_needs_explicit_audio_test"
