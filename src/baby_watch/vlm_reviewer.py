"""Local offline VLM reviewer (mlx-vlm) for infant sleep posture, face-cover, and fall-risk."""
from __future__ import annotations

import json
import os
import re
import tempfile
import time
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np

from .config import WatchConfig, now_bj_iso
from .detector import AlertEvent

VLM_PROMPT = """你是严谨的本地宝宝看护视觉检查员。请严格根据画面实际像素判断，严禁臆测。只输出一个合法 JSON 对象，不要输出任何额外解释或代码块。

严格规则：
1. 先找宝宝的头部、眼睛、鼻子和嘴巴。
2. "mouth_nose_covered"（口鼻被捂住/妨碍呼吸）的严格边界：
   - 只有当**鼻孔和嘴巴正上方确实被被子、衣物、枕头完全覆盖/压住，或整张脸朝下埋进床垫导致明显窒息风险**时，才设为 true。
   - **以下常见正常状态必须设为 false（切勿误报）**：
     a) 被子/包巾只是盖在胸口、脖子或下巴下方，鼻子和嘴巴前方仍露在空气中；
     b) 宝宝正常侧睡，一侧脸颊贴着床垫，但鼻孔和嘴朝向侧前方空气、呼吸通道畅通。
3. 睡姿 "posture" 按可见事实分类：
   - "empty"：画面中确实没有宝宝
   - "prone"：脸朝下俯卧或趴睡
   - "side"：可见头部明显偏向左/右侧卧
   - "supine"：可见正脸垂直朝向正上方平躺
   - "unclear"：脸部被完全遮挡或视角看不到，无法确认睡姿
4. "summary_zh"：用不超过 25 字的纯客观中文描述你实际看到的画面。

字段：
- "baby_present": bool
- "face_visible": bool
- "posture": "side" | "supine" | "prone" | "empty" | "unclear"
- "mouth_nose_covered": bool
- "near_edge_or_fall_risk": bool
- "summary_zh": string

只输出 JSON："""


@dataclass
class VlmVerdict:
    ts_bj: str
    baby_present: bool
    posture: str
    mouth_nose_covered: bool
    near_edge_or_fall_risk: bool
    summary_zh: str
    latency_sec: float

    def to_dict(self) -> dict:
        return {
            "ts_bj": self.ts_bj,
            "baby_present": self.baby_present,
            "posture": self.posture,
            "mouth_nose_covered": self.mouth_nose_covered,
            "near_edge_or_fall_risk": self.near_edge_or_fall_risk,
            "summary_zh": self.summary_zh,
            "latency_sec": round(self.latency_sec, 2),
        }


def parse_vlm_json(raw_text: str, latency_sec: float = 0.0) -> VlmVerdict:
    text = (raw_text or "").strip()
    m = re.search(r"\{[\s\S]*\}", text)
    if not m:
        return VlmVerdict(
            ts_bj=now_bj_iso(),
            baby_present=False,
            posture="unclear",
            mouth_nose_covered=False,
            near_edge_or_fall_risk=False,
            summary_zh="视觉模型未返回结构化结果",
            latency_sec=latency_sec,
        )
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return VlmVerdict(
            ts_bj=now_bj_iso(),
            baby_present=False,
            posture="unclear",
            mouth_nose_covered=False,
            near_edge_or_fall_risk=False,
            summary_zh="视觉模型输出解析失败",
            latency_sec=latency_sec,
        )

    posture = str(obj.get("posture", "unclear")).strip().lower()
    if posture not in ("side", "supine", "prone", "empty", "unclear"):
        posture = "unclear"

    return VlmVerdict(
        ts_bj=now_bj_iso(),
        baby_present=bool(obj.get("baby_present", posture != "empty")),
        posture=posture,
        mouth_nose_covered=bool(obj.get("mouth_nose_covered", False)),
        near_edge_or_fall_risk=bool(obj.get("near_edge_or_fall_risk", False)),
        summary_zh=str(obj.get("summary_zh", ""))[:60] or f"睡姿:{posture}",
        latency_sec=latency_sec,
    )


def evaluate_verdict(cfg: WatchConfig, verdict: VlmVerdict) -> list[AlertEvent]:
    """Applies infant care rules (early-month default: side=OK, supine=alert, prone/cover/fall=critical)."""
    if not verdict.baby_present or verdict.posture == "empty":
        return []

    alerts: list[AlertEvent] = []
    if verdict.mouth_nose_covered or verdict.posture == "prone":
        reason = "口鼻疑似被遮挡/捂脸" if verdict.mouth_nose_covered else "检测到趴睡姿态"
        alerts.append(
            AlertEvent(
                alert_type="VLM_AIRWAY_OR_PRONE",
                severity="critical",
                title=f"宝宝看护紧急告警：{reason}",
                message=f"本机视觉复核发现{reason}（{verdict.summary_zh}），请立即查看宝宝！",
                ts_bj=verdict.ts_bj,
                metrics=verdict.to_dict(),
            )
        )

    if verdict.near_edge_or_fall_risk:
        alerts.append(
            AlertEvent(
                alert_type="VLM_FALL_RISK",
                severity="critical",
                title="宝宝看护紧急告警：疑似床沿/摔床风险",
                message=f"本机视觉复核发现床沿或翻爬风险（{verdict.summary_zh}），请立即查看！",
                ts_bj=verdict.ts_bj,
                metrics=verdict.to_dict(),
            )
        )

    if verdict.posture == "supine" and cfg.alert_on_supine:
        alerts.append(
            AlertEvent(
                alert_type="VLM_SUPINE_POSTURE",
                severity="high",
                title="宝宝看护提醒：当前为仰睡",
                message=f"早月龄规则提醒：检测到宝宝仰睡（{verdict.summary_zh}），请确认并协助调整为侧睡。",
                ts_bj=verdict.ts_bj,
                metrics=verdict.to_dict(),
            )
        )

    return alerts


class LocalMlxVlmReviewer:
    """Keeps Qwen2.5-VL loaded in local Apple Silicon unified memory (offline, zero cloud upload)."""

    def __init__(self, cfg: WatchConfig):
        self.cfg = cfg
        self._model = None
        self._processor = None
        self._model_config = None
        self._last_alert_ts: dict[str, float] = {}

    def load(self) -> None:
        if self._model is not None:
            return
        from mlx_vlm import load as mlx_load
        from mlx_vlm.utils import load_config

        self._model, self._processor = mlx_load(self.cfg.vlm_model_id)
        self._model_config = load_config(self.cfg.vlm_model_id)

    def _can_fire(self, alert_type: str, now_mono: float) -> bool:
        prev = self._last_alert_ts.get(alert_type)
        return prev is None or (now_mono - prev) >= self.cfg.alert_cooldown_sec

    def _mark_fired(self, alert_type: str, now_mono: float) -> None:
        self._last_alert_ts[alert_type] = now_mono

    def review_frame(self, bgr_frame: np.ndarray, now_mono: float) -> tuple[VlmVerdict, list[AlertEvent]]:
        self.load()
        from mlx_vlm import generate
        from mlx_vlm.prompt_utils import apply_chat_template

        # Downscale 2560x1440 -> 1024px wide for fast, sharp inference without wasting memory
        h, w = bgr_frame.shape[:2]
        if w > 1024:
            nh = int(h * 1024 / w)
            bgr_frame = cv2.resize(bgr_frame, (1024, nh), interpolation=cv2.INTER_AREA)

        fd, tmp_jpg = tempfile.mkstemp(prefix="bw_vlm_", suffix=".jpg")
        os.close(fd)
        t0 = time.monotonic()
        try:
            cv2.imwrite(tmp_jpg, bgr_frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
            formatted = apply_chat_template(
                self._processor,
                self._model_config,
                VLM_PROMPT,
                num_images=1,
            )
            out = generate(
                self._model,
                self._processor,
                formatted,
                [tmp_jpg],
                max_tokens=160,
                temperature=0.0,
                verbose=False,
            )
            raw = out.text if hasattr(out, "text") else str(out)
        finally:
            if os.path.exists(tmp_jpg):
                os.remove(tmp_jpg)

        verdict = parse_vlm_json(raw, latency_sec=time.monotonic() - t0)
        candidates = evaluate_verdict(self.cfg, verdict)
        fired: list[AlertEvent] = []
        for ev in candidates:
            if self._can_fire(ev.alert_type, now_mono):
                self._mark_fired(ev.alert_type, now_mono)
                fired.append(ev)
        return verdict, fired
