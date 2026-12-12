"""Unit tests for baby_watch lightweight detector, alerter, and secret masking."""
from __future__ import annotations

import numpy as np

from baby_watch.alerter import MultiChannelAlerter
from baby_watch.audio import AudioWatchDetector, analyze_pcm16
from baby_watch.config import WatchConfig
from baby_watch.detector import AlertEvent, BabyWatchDetector
from baby_watch.stream import mask_secret
from baby_watch.vlm_reviewer import evaluate_verdict, parse_vlm_json


def _solid_frame(val: int, h: int = 180, w: int = 320) -> np.ndarray:
    return np.full((h, w, 3), val, dtype=np.uint8)


def test_mask_secret():
    assert mask_secret("rtsp://admin:SECRET@198.51.100.10:554", "SECRET") == "rtsp://admin:***@198.51.100.10:554"


def test_empty_crib_does_not_alert_face_missing():
    cfg = WatchConfig(face_missing_alert_sec=5.0, cover_alert_sec=5.0)
    det = BabyWatchDetector(cfg, use_cascade=False)
    frame = _solid_frame(120)
    alerts = []
    for t in range(0, 12, 2):
        _, evs = det.process_frame(frame, float(t), face_count_override=0)
        alerts.extend(evs)
    assert alerts == []


def test_occupied_then_face_missing_triggers_once_within_cooldown():
    cfg = WatchConfig(face_missing_alert_sec=4.0, alert_cooldown_sec=30.0)
    det = BabyWatchDetector(cfg, use_cascade=False)
    frame = _solid_frame(120)

    # First frame sees a face -> crib is occupied
    _, evs = det.process_frame(frame, 0.0, face_count_override=1)
    assert evs == []

    # Next frames lose face visibility
    fired = []
    for t in (2.0, 4.0, 6.0, 8.0):
        _, evs = det.process_frame(frame, t, face_count_override=0)
        fired.extend(evs)

    assert len(fired) == 1
    assert fired[0].alert_type == "FACE_NOT_VISIBLE"


def test_dark_cover_triggers_critical_alert():
    cfg = WatchConfig(cover_luma_threshold=20.0, cover_std_threshold=8.0, cover_alert_sec=4.0)
    det = BabyWatchDetector(cfg, use_cascade=False)
    dark = _solid_frame(5)

    fired = []
    for t in (0.0, 2.0, 4.0, 6.0):
        _, evs = det.process_frame(dark, t, face_count_override=0)
        fired.extend(evs)

    assert any(e.alert_type == "COVER_OCCLUDED" and e.severity == "critical" for e in fired)


def test_alerter_dry_run_and_speaker_default_off(tmp_path):
    cfg = WatchConfig(
        bark_url_file=str(tmp_path / "missing_bark.txt"),
        alert_toggle_file=str(tmp_path / "alert_enabled.json"),
    )
    assert cfg.camera_speaker_enabled is False

    ev = AlertEvent(
        alert_type="FACE_NOT_VISIBLE",
        severity="high",
        title="test",
        message="msg",
        ts_bj="2026-12-11T13:00:00+08:00",
    )
    res_dry = MultiChannelAlerter(cfg, dry_run=True).send(ev)
    assert res_dry == {"mode": "dry_run_suppressed"}

    # Even when not dry_run, default toggle is OFF -> suppressed
    res_muted = MultiChannelAlerter(cfg, dry_run=False).send(ev)
    assert res_muted == {"mode": "alerts_muted_by_switch"}


def test_default_detector_init_and_process_without_override():
    cfg = WatchConfig()
    det = BabyWatchDetector(cfg)
    frame = _solid_frame(120)
    metrics, alerts = det.process_frame(frame, 0.0)
    assert metrics.face_count >= 0
    assert alerts == []


def test_audio_crying_and_sudden_loud_sound():
    cfg = WatchConfig(cry_rms_db_threshold=-30.0, cry_alert_sec=4.0, loud_peak_db_threshold=-10.0, loud_delta_db_threshold=15.0)
    det = AudioWatchDetector(cfg)
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)

    # Quiet ambient baseline
    quiet = (np.sin(2 * np.pi * 120 * t) * 50).astype(np.int16)
    m0, ev0 = det.process_pcm(quiet, 0.0, sr)
    assert ev0 == []
    assert m0.rms_db < -40.0

    # Sustained 800Hz cry-band signal
    cry = (np.sin(2 * np.pi * 800 * t) * 5000).astype(np.int16)
    fired = []
    for ts in (2.0, 4.0, 6.0):
        _, evs = det.process_pcm(cry, ts, sr)
        fired.extend(evs)
    assert any(e.alert_type == "CRYING_DETECTED" for e in fired)

    # Sudden loud impact (peak near full scale)
    bang = quiet.copy()
    bang[1000:1200] = 28000
    _, ev_bang = det.process_pcm(bang, 8.0, sr)
    assert any(e.alert_type == "SUDDEN_LOUD_SOUND" and e.severity == "critical" for e in ev_bang)


def test_audio_cough_or_choking_burst():
    cfg = WatchConfig(
        cough_peak_db_threshold=-18.0,
        cough_delta_db_threshold=15.0,
        cough_burst_window_sec=12.0,
        cough_burst_count=3,
        loud_peak_db_threshold=-5.0,
    )
    det = AudioWatchDetector(cfg)
    sr = 16000
    t = np.linspace(0, 2.0, sr * 2, endpoint=False)
    quiet = (np.sin(2 * np.pi * 120 * t) * 50).astype(np.int16)
    det.process_pcm(quiet, 0.0, sr)

    # 3 short mid-high frequency cough bursts within 6 seconds
    burst = quiet.copy()
    burst[2000:3600] = (np.sin(2 * np.pi * 700 * t[:1600]) * 8000).astype(np.int16)
    fired = []
    for ts in (2.0, 4.0, 6.0):
        _, evs = det.process_pcm(burst, ts, sr)
        fired.extend(evs)
    assert any(e.alert_type == "COUGH_OR_CHOKING_BURST" and e.severity == "critical" for e in fired)


def test_vlm_early_month_rules():
    cfg = WatchConfig(alert_on_supine=True)

    # Side sleep without cover -> OK (no alert)
    v_side = parse_vlm_json(
        '{"baby_present": true, "posture": "side", "mouth_nose_covered": false, "near_edge_or_fall_risk": false, "summary_zh": "侧睡正常"}'
    )
    assert evaluate_verdict(cfg, v_side) == []

    # Supine -> high alert for early-month care
    v_supine = parse_vlm_json(
        '{"baby_present": true, "posture": "supine", "mouth_nose_covered": false, "near_edge_or_fall_risk": false, "summary_zh": "平躺仰睡"}'
    )
    evs_supine = evaluate_verdict(cfg, v_supine)
    assert len(evs_supine) == 1 and evs_supine[0].alert_type == "VLM_SUPINE_POSTURE"

    # Prone or mouth/nose covered + fall risk -> critical alerts
    v_danger = parse_vlm_json(
        '{"baby_present": true, "posture": "prone", "mouth_nose_covered": true, "near_edge_or_fall_risk": true, "summary_zh": "趴睡捂脸且靠床沿"}'
    )
    evs_danger = evaluate_verdict(cfg, v_danger)
    types = {e.alert_type for e in evs_danger}
    assert types == {"VLM_AIRWAY_OR_PRONE", "VLM_FALL_RISK"}
    assert all(e.severity == "critical" for e in evs_danger)



