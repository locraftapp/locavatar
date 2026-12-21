# LocAvatar NVIDIA Beta：Windows 安装说明

内部测试版 0.1.3：Windows x64、RTX 4090（CUDA 12.4 / SM89）。不代表
RTX 5090、AMD 或其他显卡已经支持。需要兼容的 NVIDIA 官方驱动和
Microsoft Visual C++ x64 运行库；不随包修改驱动或系统 PATH。
NSIS 安装器内置 Microsoft WebView2 Evergreen 离线安装程序。主安装器
是未签名的内部版本；先通过可信渠道核对 SHA-256，不要添加未知签名信任。

## 安装与首次启动

把 NSIS 安装器、CUDA 运行库 ZIP 和随附的 PowerShell 脚本留在同一目录。
使用发布时另行核对的两条 SHA-256，从该目录运行：

~~~powershell
.\Install-LocAvatar-NVIDIA.ps1 -InstallerSha256 '<NSIS SHA-256>' -RuntimeSha256 '<runtime ZIP SHA-256>'
~~~

也可先双击 NSIS 安装器，不立即启动 App，再执行以下命令。如果安装时
选择其他目录，向脚本传入实际的 Beta 安装目录。

~~~powershell
.\Install-LocAvatar-NVIDIA-Runtime.ps1 -ArchiveSha256 '<runtime ZIP SHA-256>' -InstallDirectory "$env:LOCALAPPDATA\LocAvatar NVIDIA Beta"
~~~

默认安装目录为 %LOCALAPPDATA%\LocAvatar NVIDIA Beta。运行库放到 Beta
安装目录的 resources\win-nvidia，不修改机器级 PATH。运行库安装脚本先
验证整个归档，再校验每个文件，不接受旧 LocAvatar 的目录。模型、
生成缓存和其他数据由 Beta 保存到 %APPDATA%\LocAvatar NVIDIA Beta，
本地后端使用 18894，不连接旧版的 8894。

从「开始」菜单启动 LocAvatar NVIDIA Beta。默认人像和原生推理三个
侧车程序随 App 安装。首启再取得模型，核心视频、TTS 和相关清单
约 42.5 GB；ASR/VAD 与 NanoVSR 是可选组件。下载固定至官方源的
30d223fc2caafceb1785193a38465d8ca0ea8bad，各文件下载完成后以 SHA-256
校验后写入。首次启动的速查不重哈希自行复制的缓存。如已经有合规完整模型，
可仅在本次启动进程设置 LOCAVATAR_MODEL_ROOT 指向其目录，避免复制。

~~~powershell
$engine = Join-Path $env:LOCALAPPDATA 'LocAvatar NVIDIA Beta\resources\win-nvidia'
& (Join-Path $engine 'Verify-LocAvatar-Models.ps1') -ModelRoot 'D:\my-verified-model-cache'
& (Join-Path $engine 'Verify-LocAvatar-Models.ps1') -ModelRoot 'D:\my-verified-model-cache' -Voice
~~~

全量校验会读取每一份权重。-Voice 额外校验 VAD/ASR，-Upscale 独立校验
NanoVSR。报告坏文件时检查并移开对应文件，再从 App 重新下载。内部
mock 大文件的环境开关在该发行构建中不生效。

在「文字」模式下，无麦克风也可使用。不配置 LLM 时，应用走本地固定
回复模板；语音播报仍需 MOSS TTS。切换到「语音」模式才请求麦克风，
需另安装 SenseVoice + Silero。出现窗口、海报或 phase=ready 不等于已经
跑了 NVIDIA 推理；以本地原生媒体回合是否成功为准。

## 卸载

关闭 Beta 后运行 Remove-LocAvatar-NVIDIA-Runtime.ps1（可带 -WhatIf
预览），再在 Windows 已安装应用中卸载 LocAvatar NVIDIA Beta。
NSIS 不负责后来独立添加的 CUDA 文件；清理脚本仅删除本次登记且 SHA
仍匹配的运行库。原 LocAvatar、用户文件、模型和 AppData 均保留。

## 构建和授权边界

~~~powershell
.\scripts\test-windows-nvidia-package.ps1
.\scripts\build-windows-nvidia-installer.ps1
.\scripts\build-windows-nvidia-runtime.ps1 -LibTorchRoot '<LibTorch 2.5.1+cu124>' -FFmpegRoot '<FFmpeg root>' -OutputDirectory '<不含旧归档的私有输出目录>'
~~~

先使用 docs/windows-nvidia-engine.md 构建并校验本地 SM89 引擎，同时
准备 Node/npm、Rust/MSVC 和与 Cargo 锁一致的 ONNX Runtime。默认 NSIS
输出在 build-win\desktop-installer-cargo\release\bundle\nsis。
CUDA/cuDNN/LibTorch/FFmpeg 分包用于本机获准测试；它不包含驱动、
系统字体、用户模型或音视频内容。生产分发前必须核实 Vidu S3 的
地区与用途授权以及所有组件的再分发条件。本次没有向仓库或公网发布。
