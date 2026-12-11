# LocAvatar Desktop App (Tauri 2 + React + TypeScript)

Cross-platform desktop GUI for **LocAvatar**, targeting **Linux**, **Windows**, and **macOS**.

- Visual design tokens & layout follow `locraft-app-macos` (`m5pro-dev` branch, `docs/ui-replication/`).
- Native host architecture follows `locraft-app-windows` (`Tauri 2` + Rust process/model management).
- **Zero-Python Native Runtime**: All VAD (`Silero`), ASR (`SenseVoice`), TTS & voice cloning (`MOSS-TTS-Nano`), SentencePiece tokenization, portrait resizing/blurring, LLM SSE streaming, and `vidu_generate --live-worker` orchestration run natively inside the Rust Tauri backend (`ort` + `axum` WebSocket), with no Python dependency.

---

## Prerequisites

- **Node.js** `>= 18` (LTS 20 recommended) & `npm`
- **Rust** (`rustup` / `cargo` `>= 1.77`)
- **Platform dependencies**:
  - **Windows**:
    - [Microsoft C++ Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) (select **"Desktop development with C++"**)
    - [WebView2 Runtime](https://developer.microsoft.com/en-us/microsoft-edge/webview2/) (pre-installed on Windows 10/11)
  - **Linux (Ubuntu 22.04/24.04+)**:
    - `libwebkit2gtk-4.1-dev`, `build-essential`, `curl`, `wget`, `file`, `libxdo-dev`, `libssl-dev`, `libayatana-appindicator3-dev`, `librsvg2-dev`
  - **macOS**:
    - Xcode Command Line Tools (`xcode-select --install`)

---

## Quick Start on Windows (AMD / x64)

### 1. Clone & Checkout `app` Branch

```powershell
git clone https://github.com/locraftapp/locavatar.git
cd locavatar
git checkout app
cd apps\desktop
```

### 2. Install Frontend Dependencies & Launch Tauri Dev Window

```powershell
npm install
npm run tauri dev
```

This compiles the Rust Tauri 2 host (`src-tauri/`) and opens the native frameless **LocAvatar** desktop window (`1480×960`).

### 3. Build Windows Installer (`.exe` / `.msi`)

```powershell
npm run tauri build
```

Output installers are placed under:
- `apps\desktop\src-tauri\target\release\bundle\nsis\LocAvatar_0.1.0_x64-setup.exe`
- `apps\desktop\src-tauri\target\release\bundle\msi\LocAvatar_0.1.0_x64_en-US.msi`

### 4. Connecting to `vidu_live.py` from Windows

If the inference engine (`vidu_generate` + `vidu_live.py`) runs on a Linux GPU server while you test the GUI on your Windows machine:

1. Forward port `8894` over SSH from Windows PowerShell:
   ```powershell
   ssh -N -L 8894:127.0.0.1:8894 <user>@<linux-gpu-host>
   ```
2. In the **LocAvatar** desktop app, open **Settings** → **Service Endpoint**, verify it is set to `http://127.0.0.1:8894` (or point directly to your LAN server URL), and click **Save & Reconnect**.
3. Return to **Live Avatar** — the sidebar status indicator will turn green (**Service Online**), and you can test portrait upload/resizing, voice cloning, LLM chat, WebRTC audio/video streaming, and end-to-end latency telemetry.

> **Note on WebRTC & Microphone**: Using `http://127.0.0.1:8894` via SSH tunnel or localhost is treated as a secure context by WebView2, so microphone capture (`getUserMedia`) and WebRTC work out of the box.

---

## Linux Containerized Build (Docker)

On older Linux distributions (e.g., CentOS 7) lacking `webkit2gtk-4.1`, use the provided Ubuntu 24.04 Dockerfile:

```bash
cd apps/desktop
docker build -f Dockerfile.linux-build -t locavatar-desktop-builder .
```
