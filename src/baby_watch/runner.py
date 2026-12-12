"""Main CLI runner and lightweight LAN status server for baby_watch."""
from __future__ import annotations

import argparse
import http.server
import json
import os
import shutil
import socketserver
import subprocess
import sys
import threading
import time
from typing import Optional

import cv2

from .alerter import MultiChannelAlerter
from .audio import AudioWatchDetector, RtspAudioGrabber
from .config import WatchConfig, now_bj_iso
from .detector import BabyWatchDetector
from .stream import RtspFrameGrabber
from .vlm_reviewer import LocalMlxVlmReviewer


def _write_json_atomic(path: str, data: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(tmp, path)


def _append_jsonl(path: str, record: dict) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_alert_enabled(cfg: WatchConfig) -> bool:
    path = cfg.expanded_alert_toggle_file()
    if not os.path.exists(path):
        return False
    try:
        return bool(json.loads(open(path, "r", encoding="utf-8").read()).get("enabled", False))
    except Exception:
        return False


def _set_alert_enabled(cfg: WatchConfig, enabled: bool) -> bool:
    _write_json_atomic(
        cfg.expanded_alert_toggle_file(),
        {"enabled": bool(enabled), "updated_bj": now_bj_iso()},
    )
    return bool(enabled)


def read_status(cfg: WatchConfig, tail: int = 15) -> dict:
    status_path = cfg.expanded_status_file()
    log_path = cfg.expanded_log_file()
    timeline_path = cfg.expanded_timeline_file()
    status = {}
    if os.path.exists(status_path):
        try:
            status = json.loads(open(status_path, "r", encoding="utf-8").read())
        except Exception:
            status = {"error": "status file unreadable"}
    events = []
    if os.path.exists(log_path):
        lines = open(log_path, "r", encoding="utf-8").read().splitlines()
        for line in lines[-tail:]:
            try:
                events.append(json.loads(line))
            except Exception:
                pass
    timeline = []
    if os.path.exists(timeline_path):
        lines = open(timeline_path, "r", encoding="utf-8").read().splitlines()
        for line in lines[-tail:]:
            try:
                timeline.append(json.loads(line))
            except Exception:
                pass
    status["alert_enabled"] = _read_alert_enabled(cfg)
    return {"status": status, "recent_events": events, "vlm_timeline": timeline}


POSTURE_ZH = {
    "side": "侧睡（正常）",
    "supine": "仰睡（需提醒）",
    "prone": "趴睡（紧急）",
    "empty": "空床",
    "unclear": "暂未看清",
}


def render_dashboard_html(payload: dict) -> str:
    st = payload.get("status", {})
    vlm = (st.get("vlm") or {}).get("last_verdict") or {}
    aud = (st.get("audio") or {}).get("last_audio") or {}
    posture = POSTURE_ZH.get(vlm.get("posture", ""), "等待首次分析")
    summary = vlm.get("summary_zh", "等待模型返回...")
    cover_txt = "疑似被遮挡！" if vlm.get("mouth_nose_covered") else "口鼻正常"
    fall_txt = "床沿危险！" if vlm.get("near_edge_or_fall_risk") else "床内安全"
    alert_on = bool(st.get("alert_enabled", False))
    mode_txt = "报警提醒已开启" if (alert_on and not st.get("dry_run")) else "报警提醒已关闭（静音观察）"
    btn_cls = "btn-on" if alert_on else "btn-off"
    btn_txt = "🔔 报警提醒：已开启（点此关闭）" if alert_on else "🔕 报警提醒：已关闭（点此开启）"
    rms = aud.get("rms_db", "--")
    updated = st.get("updated_bj", "--")

    tl_rows = ""
    for item in reversed(payload.get("vlm_timeline", [])[-12:]):
        t = str(item.get("ts_bj", ""))[11:19]
        p = POSTURE_ZH.get(item.get("posture", ""), item.get("posture", ""))
        s = item.get("summary_zh", "")
        tl_rows += f"<tr><td>{t}</td><td>{p}</td><td>{s}</td></tr>"
    if not tl_rows:
        tl_rows = "<tr><td colspan='3'>暂无记录，稍后自动刷新</td></tr>"

    ev_rows = ""
    for ev in reversed(payload.get("recent_events", [])[-10:]):
        t = str(ev.get("ts_bj", ""))[11:19]
        ev_rows += f"<tr><td>{t}</td><td>{ev.get('title','')}</td><td>{ev.get('message','')}</td></tr>"
    if not ev_rows:
        ev_rows = "<tr><td colspan='3'>暂无异常告警</td></tr>"

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>宝宝本地看护看板</title>
<style>
body{{font-family:-apple-system,BlinkMacSystemFont,"PingFang SC",sans-serif;background:#0f172a;color:#e2e8f0;margin:0;padding:16px;}}
.card{{background:#1e293b;border-radius:14px;padding:16px;margin-bottom:14px;}}
.big{{font-size:24px;font-weight:700;color:#38bdf8;margin:6px 0;}}
.meta{{font-size:13px;color:#94a3b8;line-height:1.7;}}
.bar{{display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;gap:8px;flex-wrap:wrap;}}
.btn{{background:#334155;color:#e2e8f0;border:none;border-radius:8px;padding:6px 12px;font-size:13px;cursor:pointer;}}
.btn.active{{background:#0284c7;color:#fff;}}
.btn-on{{background:#dc2626;color:#fff;border:none;border-radius:10px;padding:10px 16px;font-size:15px;font-weight:700;cursor:pointer;}}
.btn-off{{background:#334155;color:#e2e8f0;border:1px solid #475569;border-radius:10px;padding:10px 16px;font-size:15px;font-weight:700;cursor:pointer;}}
.video-wrap{{width:100%;aspect-ratio:16/9;max-height:480px;background:#020617;border-radius:10px;overflow:hidden;margin:8px 0;}}
.video-wrap iframe{{width:100%;height:100%;border:0;display:block;}}
table{{width:100%;border-collapse:collapse;font-size:13px;}}
th,td{{text-align:left;padding:8px 6px;border-bottom:1px solid #334155;}}
th{{color:#94a3b8;}}
</style></head><body>
<div class="card">
  <div class="bar">
    <div class="meta" id="hdr">本地纯内网看护 · {mode_txt} · 更新 {updated}</div>
    <button id="alertToggleBtn" class="{btn_cls}" onclick="toggleAlerts()">{btn_txt}</button>
  </div>
  <div class="video-wrap">
    <img id="liveStream" src="/live.mjpeg" alt="正在连接实时画面..." style="width:100%;height:100%;object-fit:contain;display:block;background:#020617;">
  </div>
  <div style="margin:8px 0;display:flex;align-items:center;gap:10px;flex-wrap:wrap;">
    <span class="meta">实时声音监听：</span>
    <audio id="liveAudio" src="/live.mp3" controls preload="none" style="height:34px;flex:1;min-width:220px;"></audio>
  </div>
  <div class="big" id="posture">{posture}</div>
  <div class="meta" id="summary">{summary} ｜ {cover_txt} ｜ {fall_txt}</div>
  <div class="meta" id="stats">房间音量：{rms} dB ｜ 视频帧：{st.get('frames_ok',0)}（错 {st.get('frames_err',0)}）｜ 7B 复核：{(st.get('vlm') or {}).get('checks_ok',0)} 次</div>
</div>
<div class="card"><b>最近睡姿时间线（纯文字，不存图）</b>
<table><thead><tr><th>时间</th><th>睡姿</th><th>描述</th></tr></thead><tbody id="tlBody">{tl_rows}</tbody></table></div>
<div class="card"><b>最近异常记录</b>
<table><thead><tr><th>时间</th><th>类型</th><th>说明</th></tr></thead><tbody id="evBody">{ev_rows}</tbody></table></div>
<script>
const POSTURE_ZH = {{"side":"侧睡（正常）","supine":"仰睡（需提醒）","prone":"趴睡（紧急）","empty":"空床","unclear":"暂未看清"}};
let currentAlertEnabled = {str(alert_on).lower()};
function renderToggleBtn(on){{
  currentAlertEnabled = !!on;
  const btn = document.getElementById('alertToggleBtn');
  if (!btn) return;
  btn.className = currentAlertEnabled ? 'btn-on' : 'btn-off';
  btn.textContent = currentAlertEnabled ? '🔔 报警提醒：已开启（点此关闭）' : '🔕 报警提醒：已关闭（点此开启）';
}}
async function toggleAlerts(){{
  try {{
    const r = await fetch('/api/alert-toggle', {{
      method: 'POST',
      headers: {{'Content-Type': 'application/json'}},
      body: JSON.stringify({{enabled: !currentAlertEnabled}})
    }});
    const d = await r.json();
    renderToggleBtn(d.enabled);
    refreshStatus();
  }} catch(e) {{}}
}}
async function refreshStatus(){{
  try {{
    const r = await fetch('/status');
    const d = await r.json();
    const st = d.status || {{}};
    const vlm = (st.vlm || {{}}).last_verdict || {{}};
    const aud = (st.audio || {{}}).last_audio || {{}};
    renderToggleBtn(st.alert_enabled);
    const modeTxt = (st.alert_enabled && !st.dry_run) ? '报警提醒已开启' : '报警提醒已关闭（静音观察）';
    document.getElementById('hdr').textContent = '本地纯内网看护 · ' + modeTxt + ' · 更新 ' + (st.updated_bj || '--');
    document.getElementById('posture').textContent = POSTURE_ZH[vlm.posture] || '等待首次分析';
    const cTxt = vlm.mouth_nose_covered ? '疑似被遮挡！' : '口鼻正常';
    const fTxt = vlm.near_edge_or_fall_risk ? '床沿危险！' : '床内安全';
    document.getElementById('summary').textContent = (vlm.summary_zh || '等待模型返回...') + ' ｜ ' + cTxt + ' ｜ ' + fTxt;
    document.getElementById('stats').textContent = '房间音量：' + (aud.rms_db ?? '--') + ' dB ｜ 视频帧：' + (st.frames_ok || 0) + '（错 ' + (st.frames_err || 0) + '）｜ 7B 复核：' + ((st.vlm || {{}}).checks_ok || 0) + ' 次';
    const tl = (d.vlm_timeline || []).slice(-12).reverse();
    document.getElementById('tlBody').innerHTML = tl.length ? tl.map(x => '<tr><td>'+String(x.ts_bj||'').slice(11,19)+'</td><td>'+(POSTURE_ZH[x.posture]||x.posture||'')+'</td><td>'+(x.summary_zh||'')+'</td></tr>').join('') : '<tr><td colspan="3">暂无记录</td></tr>';
    const ev = (d.recent_events || []).slice(-10).reverse();
    document.getElementById('evBody').innerHTML = ev.length ? ev.map(x => '<tr><td>'+String(x.ts_bj||'').slice(11,19)+'</td><td>'+(x.title||'')+'</td><td>'+(x.message||'')+'</td></tr>').join('') : '<tr><td colspan="3">暂无异常告警</td></tr>';
  }} catch(e) {{}}
}}
setInterval(refreshStatus, 5000);
</script>
</body></html>"""


def start_status_server(
    cfg: WatchConfig,
    host: str = "0.0.0.0",
    latest_jpeg: Optional[dict] = None,
    jpeg_lock: Optional[threading.Lock] = None,
    rtsp_secret: str = "",
) -> socketserver.ThreadingTCPServer:
    ffmpeg_bin = shutil.which("ffmpeg")
    live_proc_lock = threading.Lock()
    active_live: dict = {"proc": None, "audio_proc": None}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            path_only = self.path.split("?", 1)[0]
            if path_only == "/api/alert-toggle":
                length = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    req_obj = json.loads(raw.decode("utf-8", errors="replace"))
                    desired = bool(req_obj.get("enabled", not _read_alert_enabled(cfg)))
                except Exception:
                    desired = not _read_alert_enabled(cfg)
                new_val = _set_alert_enabled(cfg, desired)
                body = json.dumps({"enabled": new_val, "updated_bj": now_bj_iso()}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self):
            path_only = self.path.split("?", 1)[0]
            if path_only == "/live.mp3":
                if not ffmpeg_bin or not rtsp_secret:
                    self.send_response(503)
                    self.end_headers()
                    return
                url = f"rtsp://admin:{rtsp_secret}@{cfg.camera_host}:{cfg.camera_port}{cfg.sub_stream_path}"
                cmd = [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    url,
                    "-vn",
                    "-ac",
                    "1",
                    "-ar",
                    "16000",
                    "-c:a",
                    "libmp3lame",
                    "-b:a",
                    "64k",
                    "-flush_packets",
                    "1",
                    "-f",
                    "mp3",
                    "pipe:1",
                ]
                with live_proc_lock:
                    old = active_live.get("audio_proc")
                    if old is not None and old.poll() is None:
                        old.terminate()
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    active_live["audio_proc"] = proc
                self.send_response(200)
                self.send_header("Content-Type", "audio/mpeg")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                try:
                    assert proc.stdout is not None
                    while True:
                        chunk = proc.stdout.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        proc.kill()
                return
            if path_only == "/live.mp4":
                if not ffmpeg_bin or not rtsp_secret:
                    self.send_response(503)
                    self.end_headers()
                    return
                url = f"rtsp://admin:{rtsp_secret}@{cfg.camera_host}:{cfg.camera_port}{cfg.sub_stream_path}"
                cmd = [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    url,
                    "-pix_fmt",
                    "yuv420p",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-tune",
                    "zerolatency",
                    "-b:v",
                    "900k",
                    "-g",
                    "10",
                    "-c:a",
                    "aac",
                    "-ar",
                    "16000",
                    "-flush_packets",
                    "1",
                    "-movflags",
                    "frag_keyframe+empty_moov+default_base_moof",
                    "-f",
                    "mp4",
                    "pipe:1",
                ]
                with live_proc_lock:
                    old = active_live.get("proc")
                    if old is not None and old.poll() is None:
                        old.terminate()
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    active_live["proc"] = proc
                self.send_response(200)
                self.send_header("Content-Type", "video/mp4")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                try:
                    assert proc.stdout is not None
                    while True:
                        chunk = proc.stdout.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        proc.kill()
                return
            if path_only == "/live.mjpeg":
                if not ffmpeg_bin or not rtsp_secret:
                    self.send_response(503)
                    self.end_headers()
                    return
                url = f"rtsp://admin:{rtsp_secret}@{cfg.camera_host}:{cfg.camera_port}{cfg.sub_stream_path}"
                cmd = [
                    ffmpeg_bin,
                    "-v",
                    "error",
                    "-fflags",
                    "nobuffer",
                    "-flags",
                    "low_delay",
                    "-rtsp_transport",
                    "tcp",
                    "-i",
                    url,
                    "-an",
                    "-f",
                    "mpjpeg",
                    "-boundary_tag",
                    "frame",
                    "-q:v",
                    "5",
                    "pipe:1",
                ]
                with live_proc_lock:
                    old = active_live.get("proc")
                    if old is not None and old.poll() is None:
                        old.terminate()
                    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                    active_live["proc"] = proc
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.end_headers()
                try:
                    assert proc.stdout is not None
                    while True:
                        chunk = proc.stdout.read(8192)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                        self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                finally:
                    proc.terminate()
                    try:
                        proc.wait(timeout=2)
                    except Exception:
                        proc.kill()
                return
            if path_only in ("/live.jpg", "/alert.jpg"):
                data = None
                if latest_jpeg is not None and jpeg_lock is not None:
                    with jpeg_lock:
                        key = "alert_bytes" if path_only == "/alert.jpg" and latest_jpeg.get("alert_bytes") else "bytes"
                        data = latest_jpeg.get(key)
                if not data:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
                return
            if path_only == "/":
                payload = read_status(cfg, tail=15)
                body = render_dashboard_html(payload).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            if path_only in ("/status", "/status.json"):
                payload = read_status(cfg, tail=15)
                body = json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def log_message(self, format, *args):
            return

    class ReusableThreadingServer(socketserver.ThreadingTCPServer):
        allow_reuse_address = True
        daemon_threads = True

    srv = ReusableThreadingServer((host, cfg.status_http_port), Handler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    return srv


def run_loop(
    cfg: WatchConfig,
    dry_run: bool = False,
    duration_sec: Optional[float] = None,
    enable_http: bool = False,
) -> int:
    grabber = RtspFrameGrabber(cfg)
    detector = BabyWatchDetector(cfg)
    alerter = MultiChannelAlerter(cfg, dry_run=dry_run)

    rtsp_lock = threading.Lock()
    jpeg_lock = threading.Lock()
    latest_jpeg: dict = {"bytes": None, "alert_bytes": None}

    def _snapshot_alert_frame(frame_bgr=None):
        with jpeg_lock:
            if frame_bgr is not None:
                h, w = frame_bgr.shape[:2]
                if w > 960:
                    frame_bgr = cv2.resize(frame_bgr, (960, int(h * 960 / w)), interpolation=cv2.INTER_AREA)
                ok_e, buf_e = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_e:
                    latest_jpeg["alert_bytes"] = buf_e.tobytes()
                    return
            if latest_jpeg.get("bytes"):
                latest_jpeg["alert_bytes"] = latest_jpeg["bytes"]

    audio_lock = threading.Lock()
    audio_state: dict = {"enabled": cfg.audio_enabled, "chunks_ok": 0, "chunks_err": 0, "last_audio": None}
    stop_event = threading.Event()

    def _audio_worker():
        audio_grabber = RtspAudioGrabber(cfg, grabber._secret)
        audio_detector = AudioWatchDetector(cfg)
        while not stop_event.is_set():
            with rtsp_lock:
                samples, aerr = audio_grabber.grab_chunk()
            now_m = time.monotonic()
            if samples is None:
                with audio_lock:
                    audio_state["chunks_err"] += 1
                    audio_state["last_error"] = aerr
                stop_event.wait(2.0)
                continue
            ametrics, aalerts = audio_detector.process_pcm(samples, now_m)
            with audio_lock:
                audio_state["chunks_ok"] += 1
                audio_state["last_audio"] = ametrics.to_dict()
                audio_state.pop("last_error", None)
            for ev in aalerts:
                _snapshot_alert_frame()
                if cfg.vlm_enabled:
                    vlm_trigger.set()
                dispatch = alerter.send(ev)
                rec = ev.to_dict()
                rec["dispatch"] = dispatch
                _append_jsonl(cfg.expanded_log_file(), rec)
            stop_event.wait(1.0)

    audio_thread = None
    if cfg.audio_enabled:
        audio_thread = threading.Thread(target=_audio_worker, daemon=True)
        audio_thread.start()

    vlm_lock = threading.Lock()
    vlm_state: dict = {
        "enabled": cfg.vlm_enabled,
        "model_id": cfg.vlm_model_id,
        "checks_ok": 0,
        "checks_err": 0,
        "last_verdict": None,
    }
    vlm_trigger = threading.Event()

    def _vlm_worker():
        reviewer = LocalMlxVlmReviewer(cfg)
        # First check immediately on startup
        while not stop_event.is_set():
            vlm_trigger.clear()
            with rtsp_lock:
                hd_frame, herr = grabber.grab_frame("main", timeout_sec=12.0)
            if hd_frame is None:
                with vlm_lock:
                    vlm_state["checks_err"] += 1
                    vlm_state["last_error"] = herr
            else:
                try:
                    verdict, valerts = reviewer.review_frame(hd_frame, time.monotonic())
                    vdict = verdict.to_dict()
                    _append_jsonl(cfg.expanded_timeline_file(), vdict)
                    with vlm_lock:
                        vlm_state["checks_ok"] += 1
                        vlm_state["last_verdict"] = vdict
                        vlm_state.pop("last_error", None)
                    for ev in valerts:
                        _snapshot_alert_frame(hd_frame)
                        dispatch = alerter.send(ev)
                        rec = ev.to_dict()
                        rec["dispatch"] = dispatch
                        _append_jsonl(cfg.expanded_log_file(), rec)
                except Exception as exc:
                    with vlm_lock:
                        vlm_state["checks_err"] += 1
                        vlm_state["last_error"] = str(exc)[:240]
            # Wait for next interval or early trigger from lightweight/audio layer
            vlm_trigger.wait(timeout=cfg.vlm_interval_sec)

    vlm_thread = None
    if cfg.vlm_enabled:
        vlm_thread = threading.Thread(target=_vlm_worker, daemon=True)
        vlm_thread.start()

    srv = None
    if enable_http:
        srv = start_status_server(cfg, latest_jpeg=latest_jpeg, jpeg_lock=jpeg_lock, rtsp_secret=grabber._secret)

    started_bj = now_bj_iso()
    start_mono = time.monotonic()
    frames_ok = 0
    frames_err = 0
    alerts_total = 0

    try:
        while True:
            loop_t0 = time.monotonic()
            with rtsp_lock:
                frame, err = grabber.grab_frame("sub")
            now_mono = time.monotonic()

            with audio_lock:
                audio_snap = dict(audio_state)
            with vlm_lock:
                vlm_snap = dict(vlm_state)

            if frame is None:
                frames_err += 1
                state = {
                    "state": "stream_error",
                    "started_bj": started_bj,
                    "updated_bj": now_bj_iso(),
                    "dry_run": dry_run,
                    "frames_ok": frames_ok,
                    "frames_err": frames_err,
                    "alerts_total": alerts_total,
                    "last_error": err,
                    "audio": audio_snap,
                    "vlm": vlm_snap,
                }
                _write_json_atomic(cfg.expanded_status_file(), state)
            else:
                frames_ok += 1
                ok_enc, enc_buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                if ok_enc:
                    with jpeg_lock:
                        latest_jpeg["bytes"] = enc_buf.tobytes()
                metrics, alerts = detector.process_frame(frame, now_mono)
                for ev in alerts:
                    # When VLM is enabled, suppress raw Haar/YuNet FACE_NOT_VISIBLE false positives and trigger VLM instead
                    if cfg.vlm_enabled and ev.alert_type == "FACE_NOT_VISIBLE":
                        vlm_trigger.set()
                        continue
                    if cfg.vlm_enabled:
                        vlm_trigger.set()
                    alerts_total += 1
                    _snapshot_alert_frame(frame)
                    dispatch = alerter.send(ev)
                    rec = ev.to_dict()
                    rec["dispatch"] = dispatch
                    _append_jsonl(cfg.expanded_log_file(), rec)

                state = {
                    "state": "running",
                    "started_bj": started_bj,
                    "updated_bj": now_bj_iso(),
                    "dry_run": dry_run,
                    "camera_host": cfg.camera_host,
                    "frames_ok": frames_ok,
                    "frames_err": frames_err,
                    "alerts_total": alerts_total,
                    "last_metrics": metrics.to_dict(),
                    "audio": audio_snap,
                    "vlm": vlm_snap,
                    "bark_configured": os.path.exists(cfg.expanded_bark_file()),
                    "camera_speaker_enabled": cfg.camera_speaker_enabled,
                }
                _write_json_atomic(cfg.expanded_status_file(), state)

            if duration_sec is not None and (time.monotonic() - start_mono) >= duration_sec:
                break

            elapsed = time.monotonic() - loop_t0
            sleep_sec = max(0.1, cfg.sample_interval_sec - elapsed)
            time.sleep(sleep_sec)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        vlm_trigger.set()
        if audio_thread is not None:
            audio_thread.join(timeout=3.0)
        if vlm_thread is not None:
            vlm_thread.join(timeout=3.0)
        if srv is not None:
            srv.shutdown()
            srv.server_close()

    return 0 if frames_ok > 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Local-only baby watch monitor (LAN RTSP).")
    ap.add_argument("--config", help="Optional JSON config path")
    ap.add_argument("--dry-run", action="store_true", help="Observe and log only; do not sound alarms")
    ap.add_argument("--duration", type=float, default=None, help="Run for N seconds then exit")
    ap.add_argument("--http", action="store_true", help="Expose LAN JSON status endpoint")
    ap.add_argument("--status", action="store_true", help="Print current status and recent events")
    args = ap.parse_args()

    cfg = WatchConfig.load(args.config)
    if args.status:
        print(json.dumps(read_status(cfg), ensure_ascii=False, indent=2))
        return 0

    return run_loop(cfg, dry_run=args.dry_run, duration_sec=args.duration, enable_http=args.http)


if __name__ == "__main__":
    raise SystemExit(main())
