# LocAvatar NVIDIA `v1.0.0`：Windows 安装与构建说明

正式版 `v1.0.0`：面向 **Windows 10/11 (x64)** 与 **NVIDIA CUDA 显卡（Ampere `sm_80`/`sm_86`、Ada `sm_89` + `compute_89` PTX 前向兼容 Hopper `sm_90` / Blackwell `sm_120`）**，全链路 **零 Python、零 CUDA Toolkit、零 FFmpeg 外部依赖**，内置全部 4 套原生 C++/CUDA 引擎（**Vidu S3**、**SenseNova-Realita H3**、**WearAct-480p**、**Loxi-Edit**）、**NanoVSR 2×/4×**、**`nv_gpu_probe.exe` 启动硬件检测** 以及 **Higgsfield 内置示例预设**。

- **显卡与驱动**：需要 NVIDIA 官方 Game Ready / Studio 驱动 **550+**（CUDA 12.4+，RTX 50 系列推荐 570+）；**推荐 RTX 4090 / 5090（16–32 GB 显存）**。应用启动时自动探测显卡型号、算力架构、显存与驱动版本，并在低显存（< 16 GB）、Ampere 缺少硬件 FP8、缺失运行库或非 NVIDIA / 旧架构显卡上给出分级警示。
- **零系统侵入**：NSIS 安装器内置 Microsoft WebView2 Evergreen 离线安装程序与 VC++ x64 运行库，默认安装至 `%LOCALAPPDATA%\LocAvatar NVIDIA`，不修改系统 `PATH`，不随包分发 NVIDIA 驱动。
- **未签名直发包**：主安装器为未签名构建；下载后请核对发布的 SHA-256 校验值，若弹出 Windows SmartScreen 提示，点击「更多信息 → 仍要运行」即可。

---

## 安装与首次启动

从 [GitHub Release `v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0) 下载以下文件并放入同一目录：

1. `LocAvatar NVIDIA_1.0.0_x64-setup.exe`（NSIS 安装器，内置应用、4 大原生引擎、静态 `ffmpeg`/`ffprobe`、VC++ 运行库、WebView2 离线包与 Higgsfield 示例预设）
2. `LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip`（配套的 CUDA 12.4 / cuDNN 9 / LibTorch 2.5.1+cu124 零 Python 运行库）
3. `Install-LocAvatar-NVIDIA.ps1` 与 `Install-LocAvatar-NVIDIA-Runtime.ps1`（位于本仓库 `scripts/` 目录，或随 Release 下载）

### 方式一：一键校验安装（推荐）

```powershell
.\Install-LocAvatar-NVIDIA.ps1 `
  -InstallerSha256 '<LocAvatar NVIDIA_1.0.0_x64-setup.exe 的 SHA-256>' `
  -RuntimeSha256 '<LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip 的 SHA-256>'
```

### 方式二：双击安装主程序 + 展开运行库

1. 双击运行 `LocAvatar NVIDIA_1.0.0_x64-setup.exe`（安装完成后先不启动应用），默认安装至 `%LOCALAPPDATA%\LocAvatar NVIDIA`。
2. 在同一目录执行运行库安装脚本（若自定义了安装路径，请传入 `-InstallDirectory`）：

```powershell
.\Install-LocAvatar-NVIDIA-Runtime.ps1 `
  -ArchiveSha256 '<LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip 的 SHA-256>' `
  -InstallDirectory "$env:LOCALAPPDATA\LocAvatar NVIDIA"
```

### 启动与模型配置

- 从「开始」菜单启动 **LocAvatar NVIDIA**（本地后端使用端口 `18894`，数据目录为 `%APPDATA%\LocAvatar NVIDIA`，与标准开发版 `8894` 隔离）。
- 首次启动会自动完成 GPU 硬件与运行库检测，并引导下载核心权重（支持断点续传与 SHA-256 校验）。
- 若本地已有模型权重，点击「稍后」进入应用，在 **设置 → 模型管理** 分别指定以下目录即可秒扫复用：
  - Vidu S3：`avatar-mini-int4`（含 MOSS-TTS、可选 SenseVoice ASR / Silero VAD / NanoVSR）
  - SenseNova-Realita H3：`SenseNova-Realita-V1.0-Comfyui`
  - WearAct-480p：`wearact-480p-fp8`
  - Loxi-Edit：`Loxi-Edit-FP8`

---

## 卸载

先关闭 **LocAvatar NVIDIA**，运行 `scripts/Remove-LocAvatar-NVIDIA-Runtime.ps1`（可加 `-WhatIf` 预览）清理配套运行库，再在 Windows「已安装的应用」中卸载 **LocAvatar NVIDIA**。模型权重与 `%APPDATA%\LocAvatar NVIDIA` 用户数据均默认保留。

---

## 从源码构建 `v1.0.0` 安装包

```powershell
# 一键编译多架构原生 CUDA 引擎（sm_80;sm_86;sm_89 + compute_89 PTX）、前端并打包 NSIS 安装器与配套运行库 ZIP
.\scripts\build-windows-nvidia-desktop.ps1 -BundleNsis
```

产出位于 `apps\desktop\src-tauri\target\release\bundle\nsis\`：
- `LocAvatar NVIDIA_1.0.0_x64-setup.exe`（+ `.sha256`）
- `LocAvatar-NVIDIA-Runtime-v1.0.0-cu124.zip`（+ `.sha256`）

详细打包规范与零依赖验收清单请参阅 [AGENTS.md](../AGENTS.md)。
