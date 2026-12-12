# Baby Watch Local（纯本地 AI 宝宝看护监控）

把家用普通 RTSP 摄像头改造成**纯内网、零上云**的本地 AI 看护系统：

- **纯本地拉流**：局域网 RTSP 读取视频帧与音频流，画面和声音全程不出内网。
- **双层视觉判断**：轻量级人脸/体态特征检测 + 离线视觉大模型（如 Qwen2.5-VL-7B 4bit）二次复核口鼻遮挡、趴睡、蒙被等风险。
- **音频异常检测**：本地监测持续哭闹、呛咳、异常巨响。
- **本地网页看板 + 手机重要警告推送**：自带轻量状态页与「报警提醒总开关」，支持通过 Bark 等 Webhook 向手机推送告警。

## 不会写代码？直接丢给你的 AI 智能体一键安装

如果你不想自己折腾环境，直接把本仓库链接复制发给你的 AI 智能体（如 Claude Code、Codex、Cursor、Antigravity 等），附带下面这句话即可：

```text
请帮我克隆并安装这个仓库 <仓库链接>：
1. 创建 Python 虚拟环境并安装 requirements.txt 依赖；
2. 引导我填写家里摄像头的局域网 IP 和 RTSP 验证码（只保存在 ~/.config/baby-watch/，不要写进代码）；
3. 帮我配置手机 Bark 推送地址；
4. 跑通 pytest 单测并告诉我怎么启动纯内网监控看板。
```

## 手机端报警接收教程（iPhone Bark 重要警告）

本系统支持把口鼻遮挡、趴睡、吐奶等高危告警直接以**iPhone 重要警告**推送到手机（即使手机开了静音或勿扰模式也会响铃提醒）：

1. 在 iPhone App Store 搜索并安装免费开源 App **Bark**。
2. 打开 Bark，允许**通知权限**和**重要警告（Critical Alerts）**权限。
3. 复制 App 首页给你的专属推送链接（形如 `https://api.day.app/你的Key/`）。
4. 在运行监控的电脑上，把链接写进本机配置文件（切勿泄露给他人）：
   ```bash
   mkdir -p ~/.config/baby-watch
   echo "https://api.day.app/你的Key/" > ~/.config/baby-watch/bark_primary.txt
   chmod 600 ~/.config/baby-watch/bark_primary.txt
   ```
5. 如需让另一位家人（如妈妈/爸爸）的手机同时收到告警，把对方的 Bark 链接写入 `~/.config/baby-watch/bark_secondary.txt`（同样 `chmod 600`）即可。
6. 打开浏览器访问本地看板（默认 `http://127.0.0.1:8765/`），点击右上角开启**「报警提醒总开关」**，即可开始看护推送。

## 手动快速开始

### 1. 环境准备

- Python 3.10+
- `ffmpeg`
- （可选）本地 OpenAI 兼容视觉推理服务（默认 `http://127.0.0.1:8000`）

```bash
pip install -r requirements.txt
```

### 2. 配置凭据（切勿写入代码或提交 Git）

```bash
mkdir -p ~/.config/baby-watch
# 写入摄像头 RTSP 验证码 / 密码
echo "YOUR_CAMERA_CODE" > ~/.config/baby-watch/camera_code.txt
chmod 600 ~/.config/baby-watch/camera_code.txt

# （可选）写入 Bark 推送地址
echo "https://api.day.app/YOUR_BARK_KEY/" > ~/.config/baby-watch/bark_primary.txt
chmod 600 ~/.config/baby-watch/bark_primary.txt
```

参考 `.env.example` 配置环境变量（如 `BABY_WATCH_CAMERA_HOST`、`BABY_WATCH_DASHBOARD_BASE`）。

### 3. 运行测试与启动

```bash
PYTHONPATH=src pytest tests/
PYTHONPATH=src python3 -m baby_watch.runner
```

## 目录结构

- `src/baby_watch/`：核心源码（拉流、检测、音频分析、本地 VLM 复核、告警、网页状态面板）
- `models/face_detection_yunet_2023mar.onnx`：OpenCV Zoo 开源轻量人脸检测模型
- `tests/`：单元测试

## 安全与免责声明

本项目仅作为家庭看护的辅助提醒工具，不能替代人工监护。所有设备凭据与推送密钥请保存在用户目录并设置 `600` 权限，切勿提交到公开仓库。

## License

MIT
