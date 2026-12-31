<div align="center">

# LocAvatar

**本地视频生成 · S3 / H3 / Joi C1 语音数字人、WearAct 虚拟换衣、Loxi-Edit 角色替换**

[![Product](https://img.shields.io/badge/官网-locraft.app%2Fzh--cn%2Flocavatar-087db7.svg)](https://locraft.app/zh-cn/locavatar/)
[![Release](https://img.shields.io/badge/Release-Win%20NV%20v1.0.1%20(cu128)%20%C2%B7%20AMD%2FMac%20v1.0.0-e11d48.svg)](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1)
[![Platform](https://img.shields.io/badge/Platform-Linux%20%26%20Windows%20(CUDA%20%2F%20ROCm)%20%26%20macOS%20(MLX)-blue.svg)](#桌面应用)
[![Windows](https://img.shields.io/badge/Windows-NVIDIA%20v1.0.1%20(cu128)%20%26%20AMD%20v1.0.0-0078d4.svg)](#桌面应用)
[![macOS](https://img.shields.io/badge/macOS-Apple%20Silicon%20v1.0.0-blue.svg)](#macos-apple-silicon-桌面应用v100--零-homebrew-swift-mlx-dmg)
[![Joi C1-Avatar](https://img.shields.io/badge/HF-joi--c1--avatar--turbo-f43f5e.svg)](https://huggingface.co/locraftapp/joi-c1-avatar-turbo)
[![Vidu S3](https://img.shields.io/badge/HF-vidu--s3--avatar--mini--int4-yellow.svg)](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)
[![H3 Realtime](https://img.shields.io/badge/HF-h3--realtime-purple.svg)](https://huggingface.co/locraftapp/h3-realtime)
[![WearAct-480p](https://img.shields.io/badge/HF-wearact--480p--fp8-10b981.svg)](https://huggingface.co/locraftapp/wearact-480p-fp8)
[![Loxi-Edit](https://img.shields.io/badge/HF-loxi--edit--fp8-2563eb.svg)](https://huggingface.co/locraftapp/loxi-edit-fp8)
[![License](https://img.shields.io/badge/License-BUSL--1.1%20(Engine)-green.svg)](#许可协议)

[English](README.md) | **简体中文**

</div>

<p align="center">
  <a href="docs/videos/overview-zh.mp4"><img src="docs/images/overview-zh.gif" width="720" alt="S3 · H3 · WearAct · Loxi-Edit" /></a>
  <br />
  <a href="docs/videos/overview-zh.mp4"><strong>▶ 播放四模型界面同屏合集 · 22 秒</strong></a>
</p>

---

## 更新时间线 · What's New

| 日期 | 更新亮点 | 快速跳转 |
| --- | --- | --- |
| **2026-12-31** | **NEW · Joi C1-Avatar Turbo** — 单卡 RTX 4090 **540p 实时流式（`26.9–43.8 fps`、`11.6–13.6 GiB`）** + 纯 C++20/CUDA **720p 画质优先（`Full-44L + Full-36L VAE + ReCaVSR-5B FP8`）**、12 组官方预设 Web Demo 与 HF 权重包上线 | [效果与性能](#joi-c1-avatar-turbo) · [编译与部署](#joi-c1-avatar-deploy) · [HF 权重](https://huggingface.co/locraftapp/joi-c1-avatar-turbo) |
| **2026-12-27** | **Windows NVIDIA 桌面应用 `v1.0.1`（CUDA 12.8）** — 原生支持 RTX 50 Blackwell 显卡与实时流式换衣 | [桌面应用](#桌面应用) · [Release v1.0.1](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) |
| **2026-12-24** | **全平台桌面应用 `v1.0.0`** — Windows NVIDIA / AMD RDNA 3/3.5 与 macOS Apple Silicon（纯 Swift MLX）零 Python 一键安装包 | [桌面应用](#桌面应用) · [macOS MLX](#macos-apple-silicon-桌面应用v100--零-homebrew-swift-mlx-dmg) |
| **2026-12-19** | **Loxi-Edit 实时视频换人** — 纯 C++20/CUDA FP8 双阶段视频编辑（`20.8 fps`、`11.8 GiB`） | [效果与部署](#视频换人--loxi-edit) |
| **2026-12-17** | **WearAct-480p 实时视频换衣** — 纯 C++20/CUDA FP8 原生引擎（RTX 5090 `35.5 fps` / RTX 4090 `24.5–40.3 fps`、`10.6 GiB`） | [效果与性能](#实时视频换衣wearact-480p) · [快速开始](#快速开始) |
| **2026-12-14** | **SenseNova-Realita H3 + Sol-24L VAE + RTX 4090 三级异步 DMA** — 24L 非因果 VAE 与三引擎同屏对比 | [三引擎对比](#三引擎同屏对比rtx-5090--rtx-4090) · [性能数据](#性能实测) |
| **2026-12-08** | **Vidu S3 Avatar Mini** — 纯 C++20/CUDA 语音数字人（RTX 5090 `40.66 fps` / RTX 4090 `24.6–26.7 fps`） | [语音数字人](#实时语音数字人) · [快速开始](#快速开始) |

---

## 为什么选择 LocAvatar？

**LocAvatar** 将完整的「语音检测 → 语音识别 → 对话生成 → 语音合成 → 口型同步视频生成 → 2×/4× 超分输出」全部压缩到**单张本地消费级 NVIDIA GPU** 上运行，原生提供 **Vidu S3** 与 **SenseNova-Realita V1.0（MiniMax-H3）** 双 C++20/CUDA 推理引擎：

- **100% 本地闭环与隐私安全**：Silero VAD、SenseVoice-Small-INT8（ASR）、MOSS-TTS-Nano-100M（TTS + 零样本声音克隆）、**Vidu S3 / SenseNova-Realita H3** 视频生成及 **NanoVSR** 超分全链路本地执行。
- **超越实时的生成吞吐**：单卡 RTX 5090 上 Vidu S3 可达 **40.66 fps**（`384×2 → 768×1280`）与 **29.7 fps**（`480×2 → 960×1280` 实时流式）；SenseNova-Realita H3 可达 **29.0 fps**（`480×640` 原生）与 **27.6 fps**（`384` Sol-24L VAE）；单卡 RTX 4090 上 Vidu S3 `288×2` 实测 **24.57 fps**（`288` 批测均值 **26.68 fps**）、Realita H3 `Sol-24L` 可达 **21.5 fps**。
- **双引擎与多档 VAE 自由切换**：支持 **Vidu S3**（两阶段高锐度 Backbone+Refiner）与 **SenseNova-Realita H3**（17 帧因果 KV-Cache 流式推理、RefA2V / RefA2VA、FAST8 / Sol-24L / Full 36L 三档 Video VAE）。
- **任意人像 & 自由对接 LLM**：支持上传任意比例人像（`288×2` 至 `768`），开箱即用并可随时接入本地/云端 OpenAI 兼容大模型。
- **实时视频换衣（`WearAct-480p`）**：全新纯 C++20/CUDA 原生引擎（零 Python、零 LibTorch），单卡 RTX 5090 `480×832` 稳态达 **35.4–36.5 fps**（端到端 `33.76 fps`、显存 **10.69 GiB**），单卡 **RTX 4090（`sm_89`）** `480×832` 稳态达 **24.53 fps**（显存 **10.57 GiB**）、`384×672` 稳态高达 **40.25 fps**（显存 **9.30 GiB**），并已无缝集成至 Web Demo（`实时换衣 · WearAct` 模式）。

---

## 实时语音数字人

| 模型 | 演示视频 |
| --- | --- |
| **Joi C1-Avatar Turbo（最新）** | [▶ 540p 实时界面演示合集 · 中文（27 秒，RTX 4090）](https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_zh.mp4) · [英文版](https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_en.mp4) · [直达详情](#joi-c1-avatar-turbo) |
| Vidu S3 Avatar Mini | [▶ 带界面数字人合集 · 22 秒](docs/videos/demo-zh.mp4) |
| SenseNova-Realita H3 | [▶ 带界面数字人合集 · 6 例](docs/videos/h3-avatar-showcase-zh.mp4) · [网页对话演示 · 30 秒](https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_realita_h3_zh_480x2_ui.mp4) |

---

<a id="joi-c1-avatar-turbo"></a>
## Joi C1-Avatar Turbo（540p 实时 & 纯 C++ 720p）

LocAvatar 现已完整支持腾讯开源的 [**Joi C1-Avatar Turbo**](https://huggingface.co/tencent/Joi-C1-Avatar)（44 层剪枝 MiniMax-H3 W4A8 ConvRot），同时提供 **单卡 RTX 4090 540p 实时流式档**（`sr528`：`26.9–43.8 fps`、`11.6–13.6 GiB`）与 **纯 C++20/CUDA 端到端 720p 画质优先引擎**（`joi_native`：无损解包 `joi_44l_w4a8.safetensors` + `Full-36L VAE (tile=16)` + 自研 FP8 E4M3 量化版 `ReCaVSR-5B 720p` + `FlashDecoder-S`，权重已发布至 [**`locraftapp/joi-c1-avatar-turbo`**](https://huggingface.co/locraftapp/joi-c1-avatar-turbo)）。

<!-- GITHUB_INLINE_VIDEO: 将 joi_demo_540p_zh.mp4 拖入 GitHub 网页编辑框并替换下方链接即可直接内嵌播放 -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_zh.mp4">
    <img src="docs/images/joi-demo-zh.jpg" alt="播放 LocAvatar Joi C1-Avatar Turbo 540p 实时界面合集演示（中文，RTX 4090）" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_zh.mp4"><strong>▶ 播放 Joi C1-Avatar Turbo 540p 实时带界面合集演示 — 中文（RTX 4090，4 组官方案例，1600×960）</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/joi-c1-avatar-turbo/resolve/main/demos/joi_demo_540p_en.mp4"><strong>▶ 观看英文界面演示</strong></a>
</p>

### 单卡 RTX 4090（`sm_89`，24 GB）全量实测（`joi.qq.com/#tiers` 与官方旗舰示例）

相同 1080p 首帧图、原始 32 kHz 驱动语音与官方提示词实测（`sr528` 540p 实时档对齐官方 4090 540p；`hq720` 纯 C++ `Full-44L + Full-36L VAE + ReCaVSR-5B FP8` 画质对齐官方 5090 720p）：

| 官方多档用例 (`joi.qq.com`) | 比例 / 时长 | 540p 实时档 (`sr528` · FPS / TTFF / 显存) | 720p 画质优先 (`joi_native` · S1 / SR / E2E FPS) | 720p 显存 (`S1 / SR`) |
| --- | :---: | :---: | :---: | :---: |
| `hanfu_02_star_eyes`（汉服星星眼） | `1:1` · 5.17 s | `528×528` · **43.48 fps** / `0.71 s` / `11.63 GiB` | `720×720` · `18.52` / **42.00** / `12.85 fps` | `15.09 / 7.83 GiB` |
| `catgirl_01_devil`（猫娘小恶魔角） | `1:1` · 5.17 s | `528×528` · **43.80 fps** / `0.71 s` / `11.64 GiB` | `720×720` · `18.51` / **53.19** / `13.73 fps` | `15.09 / 7.83 GiB` |
| `puppy_05_hearts_wink`（卡通小狗挥爪） | `1:1` · 5.17 s | `528×528` · **43.40 fps** / `0.71 s` / `11.64 GiB` | `720×720` · `18.49` / **53.42** / `13.74 fps` | `15.09 / 7.83 GiB` |
| `G_singing_06`（歌唱舞台节拍口型） | `16:9` · 10.12 s | `960×528` · **26.97 fps** / `0.91 s` / `13.62 GiB` | `1280×720` · `11.82` / **34.07** / `8.78 fps` | `18.31 / 9.18 GiB` |
| `G_emotion_01`（情绪表达微表情） | `16:9` · 10.12 s | `960×528` · **26.91 fps** / `0.87 s` / `13.62 GiB` | `1280×720` · `11.82` / **34.32** / `8.79 fps` | `18.31 / 9.18 GiB` |
| `G_open_film_06`（电影对白特写） | `16:9` · 10.12 s | `960×528` · **26.88 fps** / `0.88 s` / `13.62 GiB` | `1280×720` · `11.61` / **34.29** / `8.67 fps` | `18.31 / 9.18 GiB` |
| `joi_shenlubai_room0`（竖屏客厅日常） | `9:16` · 8.00 s | `528×960` · **26.97 fps** / `0.87 s` / `13.58 GiB` | `720×1280` · `27.0` / **45.16** / `17.04 fps`（`TAEH3`） | `13.6 / 8.56 GiB` |

- 同时提供纯 C++ **`Full-36L + 重叠窗 NanoVSR 2×`** 档位（`704×704` 方屏单卡 24 GB 全链路常驻 `18.86 GiB`，超分 `41–43 fps`）。

<a id="joi-c1-avatar-deploy"></a>
### Joi C1-Avatar Turbo 编译与部署（CLI & Web Demo）

```bash
# 1. 从 Hugging Face 下载我们预打包的纯 C++/FP8 权重包
hf download locraftapp/joi-c1-avatar-turbo --local-dir models/joi-c1-avatar-turbo --exclude "demos/*"

# 2. 编译纯 C++20/CUDA 引擎（RTX 4090 用 arch=89，RTX 5090 用 arch=120）
arch=89
cmake -S engines/nvidia/joi/native -B build-joi-sm$arch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
cmake --build build-joi-sm$arch --target joi_native recavsr720_native -j$(nproc)

# 3. 启动 Web Demo（内置 12 组官方预设 + 540p 实时 / 720p 画质同步滑块对照报告）
PORT=8894 apps/web/run-joi-demo.sh
# 浏览器打开 http://127.0.0.1:8894/?mode=joi
# 540p 实时 & 720p 官方四档对照页：http://127.0.0.1:8894/api/joi/report/tiers/index.html
```

完整编译参数、540p 实时 CLI 与纯 C++ 720p 推理说明见 [**docs/JOI_AVATAR.md**](docs/JOI_AVATAR.md)。

---

## 三引擎同屏对比（RTX 5090 & RTX 4090）

同一张二次元角色人像（`locavatar-char-01`，3:4）与同一段本地 MOSS-TTS 48 kHz 三轮中文语音对话，在 RTX 5090 上同屏对比 **Vidu S3**、**SenseNova-Realita H3（Sol-24L VAE）** 与 **原版 H3（Pi-H3 1.5 2-step DWD）**：

<!-- GITHUB_INLINE_VIDEO: 将 char01_compare_3in1_zh_480x2.mp4 拖入 GitHub 网页编辑框并替换下方链接即可直接内嵌播放 -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_zh_480x2.mp4">
    <img src="docs/images/char01-compare-zh.jpg" alt="播放三引擎同屏对比视频（中文 480×2）" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_zh_480x2.mp4"><strong>▶ 播放 RTX 5090 三引擎同屏对比视频（480×2 → 960×1280，1080p）</strong></a>
</p>

同一套中英双语对话与角色在单卡 **RTX 4090（`sm_89`，22.5 GiB）** 上的 **`384×2`（`384×512` → `768×1024`）** 与 **`288×2`（`288×384` → `576×768`）** 三引擎同屏实测对比：

<!-- GITHUB_INLINE_VIDEO: 将 char01_compare_3in1_zh_384x2_4090.mp4 拖入 GitHub 网页编辑框并替换下方链接即可直接内嵌播放 -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_zh_384x2_4090.mp4">
    <img src="docs/images/char01-compare-4090-zh.jpg" alt="播放 RTX 4090 三引擎同屏对比视频（中文 384×2）" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_zh_384x2_4090.mp4"><strong>▶ 播放 RTX 4090 三引擎对比（384×2 → 768×1024，1080p）</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/h3-realtime/resolve/main/demos/char01_compare_3in1_zh_288x2_4090.mp4"><strong>▶ 播放 RTX 4090 实时 288×2 对比（576×768）</strong></a>
</p>

---

## 实时视频换衣（`WearAct-480p`）

LocAvatar 现已新增**纯 C++20/CUDA 12.8 原生流式视频换衣引擎（`wearact_native`）**，配套预量化 FP8 E4M3 DiT + cuDNN 9 + 64 通道 LightVAE 权重包（[`locraftapp/wearact-480p-fp8`](https://huggingface.co/locraftapp/wearact-480p-fp8)），并直接集成到 Web Demo 顶栏的 **`实时换衣 · WearAct`** 模式中。

<!-- GITHUB_INLINE_VIDEO: 将 wearact_demo_showcase_zh.mp4 拖入 GitHub 网页编辑框并替换下方链接即可直接内嵌播放 -->
<p align="center">
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_zh.mp4">
    <img src="docs/images/wearact-demo-zh.jpg" alt="播放 LocAvatar WearAct-480p 实时视频换衣界面合集演示（中文，6 组官方示例）" width="900" />
  </a>
</p>

<p align="center">
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_zh.mp4"><strong>▶ 播放 LocAvatar 实时换衣完整界面合集演示 — 中文（6 组官方案例，1600×960）</strong></a>
  &nbsp;·&nbsp;
  <a href="https://huggingface.co/locraftapp/wearact-480p-fp8/resolve/main/demos/wearact_demo_showcase_en.mp4"><strong>▶ 观看英文界面演示</strong></a>
</p>

### WearAct-480p 单卡 RTX 5090 实测性能（`480×832`，6 组官方案例全复现）

在统一输入视频、目标服装、提示词与随机种子下完整复现 6 组官方案例（官方仓库自带 `dance_01`/`dance_02` + `WearAct-Bench` 上装/下装/服装交互/全身换装），**单卡即超越官方 5 卡集群的 `35.2 fps`**，全部 `584/584` 帧零噪点、零跳帧：

| 官方案例 | 类型 | 帧数 | 官方 PyTorch BF16（稳态 / E2E） | 纯 C++/CUDA 原生引擎（稳态 / E2E） | 提速倍率 | 峰值显存（官方 → 原生） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dance_01`（粉白粗花呢外套） | Official Bundled · 上装 | 125 | 8.39 / 7.50 fps（`16.68 s`） | **35.51 / 33.76 fps**（`3.70 s`） | **4.23×** | `28.4 GiB` → **`10.69 GiB`** |
| `dance_02`（藏青荷叶边开衫） | Official Bundled · 上装 | 125 | 8.38 / 7.78 fps（`16.06 s`） | **35.50 / 33.74 fps**（`3.71 s`） | **4.24×** | `28.4 GiB` → **`10.69 GiB`** |
| `short_diversity_000002`（黑色羽绒马甲） | WearAct-Bench · 多样性 | 71 | 7.84 / 7.21 fps（`9.84 s`） | **36.03 / 30.40 fps**（`2.34 s`） | **4.60×** | `28.4 GiB` → **`10.69 GiB`** |
| `short_diversity_000003`（深绿工装荷叶裙） | WearAct-Bench · 下装 | 81 | 8.27 / 7.63 fps（`10.61 s`） | **35.63 / 31.50 fps**（`2.57 s`） | **4.31×** | `28.4 GiB` → **`10.69 GiB`** |
| `interaction_expected_000001`（蓝橙条纹 T 恤） | WearAct-Bench · 服装交互 | 57 | 7.87 / 7.11 fps（`8.02 s`） | **36.50 / 30.42 fps**（`1.87 s`） | **4.64×** | `28.4 GiB` → **`10.69 GiB`** |
| `long_video_000015`（橙红亮片连衣裙） | WearAct-Bench · 全身换装 | 125 | 8.59 / 7.96 fps（`15.70 s`） | **35.41 / 33.66 fps**（`3.71 s`） | **4.12×** | `28.4 GiB` → **`10.69 GiB`** |

### WearAct-480p RTX 4090（`sm_89`）& RTX 5090（`sm_120`）分档实测（`125 帧 / 16 chunks`）

以下均为单卡本地真机实测结果（纯 C++20/CUDA FP8 E4M3 + cuDNN 9 + 双流异步流水线，零伪影）：

| 显卡（架构） | 分辨率 | 稳态 FPS | 端到端 E2E FPS | 125 帧总耗时 | 稳态 8 帧均值 | 峰值显存 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **RTX 5090**（`sm_120`，32 GB） | `480×832` | **35.51 fps** | **33.76 fps** | `3.70 s` | `225.3 ms` | `10.69 GiB` |
| **RTX 5090**（`sm_120`，32 GB） | `384×672` | **55.08 fps** | **51.90 fps** | `2.41 s` | `145.2 ms` | `9.42 GiB` |
| **RTX 4090**（`sm_89`，24 GB） | `480×832` | **24.53 fps** | **23.26 fps** | `5.38 s` | `326.1 ms` | `10.57 GiB` |
| **RTX 4090**（`sm_89`，24 GB） | `384×672` | **40.25 fps** | **37.90 fps** | `3.30 s` | `198.7 ms` | `9.30 GiB` |

- **核心技术栈**：融合 QKV 的 FP8 E4M3 cuBLASLt GEMM（含 `sm_89` 融合 Bias 自动回退）+ FlashAttention-2（`hdim=128`）+ cuDNN 9 64 通道 LightVAE（`31.6 ms / 8f`，解码提速 **15.3×**，按形状自动探测 `mathType`）+ 双流异步流水线（运行期零 Python / LibTorch 依赖）。

---

## 实时视频换人 · Loxi-Edit

换人合集在 DEMO 界面中同步播放原视频和换人结果，侧栏展示当前案例、目标人物参考图，以及实测帧率和显存。

| 合集 · RTX 5090 | 案例数 | 稳态 FPS | E2E FPS | 显存 |
| --- | ---: | ---: | ---: | ---: |
| [▶ Genjutsu · 运动、舞蹈等七类场景](docs/videos/loxi-genjutsu-zh.mp4) | 14 | 20.83 | 20.33 | 12.18 GiB |
| [▶ Loxi-Edit · 官方案例](docs/videos/loxi-compare-zh.mp4) | 8 | 20.20 | 19.10 | 11.79–11.80 GiB |

两组合集均采用 C++/CUDA FP8 原生 480×832 或 832×480，LightVAE 编码器和解码器均为 24 通道。FPS 按案例取算术平均，显存为报告记录范围。Genjutsu 组启用了空镜门控，无人片段直接透传。

[![换人预览](docs/images/loxi-genjutsu-zh.jpg)](docs/videos/loxi-genjutsu-zh.mp4)

[**逐例性能与剪辑说明**](docs/LOXI_RESULTS.md) · [**RTX 4090 同步与复现**](docs/RTX4090_SYNC_AND_BENCHMARK.md#loxi-edit)

### 运行换人 · CLI & Web Demo

安装 [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli)，并在 LocAvatar 仓库根目录运行以下命令。[FP8 权重包](https://huggingface.co/locraftapp/loxi-edit-fp8)包含两阶段 DiT 权重和两份 VAE（共 2.83 GiB）。如需从原版权重自行量化，可参考[引擎指南](engines/nvidia/loxi-edit/README.md#export-from-the-upstream-weights)。编译需要 CUDA 12.8、cuDNN 9 开发文件、CMake 3.25+、Ninja 和 FFmpeg。RTX 4090 请改为 `arch=89`。

```bash
arch=120
hf download locraftapp/loxi-edit-fp8 --local-dir models/Loxi-Edit-FP8 --exclude "demos/*"
export LOXI_FP8_DIR="$PWD/models/Loxi-Edit-FP8"
cmake -S engines/nvidia/loxi-edit/native -B build-loxi-sm$arch -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=$arch
cmake --build build-loxi-sm$arch --target loxi_native -j4
export LOXI_NATIVE_BIN="$PWD/build-loxi-sm$arch/bin/loxi_native"

"$LOXI_NATIVE_BIN" --high "$LOXI_FP8_DIR/loxi_high_fp8_e4m3.safetensors" \
  --low "$LOXI_FP8_DIR/loxi_low_fp8_e4m3.safetensors" \
  --vae "$LOXI_FP8_DIR/lightvaew2_1_bf16.safetensors" \
  --input-video driving.mp4 --ref-image target.png --width 480 --height 832 \
  --max-frames 125 --out-mp4 swapped.mp4
```

运行 Web Demo 时，沿用上面导出的路径，并使用 Node.js 22+ 和 Python 3.10+。可选的空镜检测还需要 NumPy、PyTorch 和 torchvision。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install aiohttp
(cd apps/web && npm ci && npm run build)
LOCAVATAR_PYTHON="$PWD/.venv/bin/python" apps/web/run-loxi-demo.sh --host 127.0.0.1 --port 8894
```

打开[实时换人 · Loxi-Edit](http://127.0.0.1:8894/?mode=swap)，上传驱动视频和参考图，选择 **480×832（原生 480p · Light 24 通道）**即可使用与上面 CLI 相同的配置。网页默认档以 384×672 推理，再通过 CAS 放大到 480×832。

---

## 桌面应用

> [!IMPORTANT]
> **下载前请按硬件选择对应版本（避免下载数 GB 后运行失败）：**
> - **Windows · NVIDIA（RTX 30 / 40 / 50）** → 请下载 **[Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1)**（**CUDA 12.8**，需官方驱动 **570+**，已修复 RTX 50 Blackwell `sm_120a` 问题并新增实时流式换衣推流）；**请勿**下载旧版 `v1.0.0`（`cu124`）Windows NVIDIA 包。
> - **Windows · AMD（RDNA 3 / 3.5）与 macOS · Apple Silicon** → 请下载 **[Release `v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0)**。

**LocAvatar 桌面应用**面向三大桌面平台提供**零 Python 原生安装包**：

| 版本 | 平台与硬件支持 | 安装包与体积 | 最新下载地址 |
| --- | --- | --- | --- |
| **Windows · NVIDIA CUDA（`v1.0.1`）** | Windows 10/11 x64 · RTX 30/40/50（`sm_80`–`sm_120a` 原生，驱动 570+） | 安装程序 `414.3 MiB` + CUDA 12.8 运行库（`1,836.8` + `892.2 MiB`） | [Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) · [`安装程序 EXE`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe) · [`CUDA 运行库`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip) · [`Torch 运行库`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip) · [`一键脚本 PS1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA.ps1) |
| **Windows · AMD ROCm（`v1.0.0`）** | Windows 10/11 x64 · RDNA 3 / 3.5（`gfx1100`–`gfx1151`，Adrenalin 驱动） | 一体化安装程序 `168.1 MB` | [`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe.sha256) |
| **macOS · Apple Silicon（`v1.0.0`）** | macOS 14+ `arm64` · M 系列芯片（推荐 24 GB+ 统一内存） | 零 Homebrew DMG `87.2 MB` | [`LocAvatar_1.0.0_aarch64.dmg`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg.sha256) |

### NVIDIA CUDA Windows 桌面应用（`v1.0.1` · CUDA 12.8 · 原生 RTX 50 Blackwell 支持）

面向 **NVIDIA RTX 30 / 40 / 50 系列显卡的 Windows 10/11（x64）电脑**，**LocAvatar NVIDIA（[`v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1)）** 现提供**零 Python NSIS 安装程序（[`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe)，414.3 MiB）** 与配套 **CUDA 12.8.1 / cuDNN 9.10.2.21 / LibTorch 2.7.1+cu128** 双分卷校验运行库（[`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip)，1,836.8 MiB + [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip)，892.2 MiB），无需在目标机安装 Python、CUDA Toolkit 或 FFmpeg，即可全本地跑通 4 大核心模型：

- **4 大模型全原生零 Python 运行**：**Vidu S3**（`vidu_generate.exe` + `vidu_worker.dll`）、**SenseNova-Realita H3**（纯 Rust 原生 `h3_native` + `h3_stream_daemon.exe`，**彻底消除 Python 依赖**）、**WearAct-480p**（`wearact_native.exe`，支持常驻 `--live-worker` 实时流式换衣、**OBS Clean Feed** 独立纯净窗口与推流中热切换服装）、**Loxi-Edit**（`loxi_native.exe`），以及 **NanoVSR 2×/4×** 实时超分与全离线本地语音链路（**MOSS-TTS**、**SenseVoice ASR**、**Silero VAD**）。
- **原生多架构 CUDA 12.8 Fat Binary（`sm_80;sm_86;sm_89;sm_90;sm_120a` + `compute_120` PTX）**：彻底修复 [Issue #4](https://github.com/locraftapp/locavatar/issues/4)（RTX 50 / Blackwell `no kernel image` 与 WearAct cuDNN 9.1 崩溃问题）。单套二进制原生覆盖 **Ampere（`sm_80`/`sm_86`，RTX 3090/3080）**、**Ada Lovelace（`sm_89`，RTX 4090/4080/4070）**、**Hopper（`sm_90`）** 与 **Blackwell（`sm_120a`，RTX 5090/5080/5070 Ti 原生 NVFP4 指令）**；同时内置静态版 `ffmpeg`/`ffprobe`、WebView2 离线包与 VC++ x64 运行库。
- **启动硬件与运行库分级检测（`nv_gpu_probe.exe`）**：启动时自动探测显卡型号、算力架构（`sm_XX`）、显存容量、驱动版本（CUDA 12.8+ / R570+）及配套 `cu128` 运行库状态；对显存不足（< 16 GB）、Ampere 缺少硬件 FP8、未安装配套运行库、驱动过旧或非 NVIDIA / 旧架构显卡自动弹出清晰的中英文警示。
- **内置 Higgsfield 开箱示例**：预置 **实时换衣（Higgsfield `01_higgsfield_black_tee` + `dance_01`）** 与 **实时换人（Higgsfield `05_fashion_walk`）** 示例视频与参考图，下载或指定模型权重后即可一键体验实时生成效果。

#### NVIDIA Windows 桌面应用实测截图（中文）

| 实时数字人 · Vidu S3（`384×672 → 768×1344`，2× 超分） | 实时数字人 · Realita H3（纯 Rust 零 Python 原生引擎） |
| :---: | :---: |
| <img src="docs/images/desktop-win-avatar-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时数字人 Vidu S3（中文）" width="440" /> | <img src="docs/images/desktop-win-h3-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时数字人 Realita H3（中文）" width="440" /> |
| **实时换衣（`WearAct-480p` · Higgsfield 内置示例 · RTX 4090 实测）** | **实时换人（`Loxi-Edit` · Higgsfield 内置示例 · RTX 4090 实测）** |
| <img src="docs/images/desktop-win-tryon-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时换衣 WearAct（中文）" width="440" /> | <img src="docs/images/desktop-win-swap-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 实时换人 Loxi-Edit（中文）" width="440" /> |

| 模型管理与 NVIDIA 显卡架构检测（`设置 → 模型管理`） |
| :---: |
| <img src="docs/images/desktop-win-models-zh.png" alt="LocAvatar NVIDIA Windows 桌面应用 - 模型管理与显卡检测（中文）" width="580" /> |

<details>
<summary><strong>展开查看英文界面截图（NVIDIA Windows App English UI）</strong></summary>

| Live Avatar · Vidu S3 (`384×672 → 768×1344`, 2× SR) | Live Avatar · Realita H3 (Zero-Python Native Rust) |
| :---: | :---: |
| <img src="docs/images/desktop-win-avatar-en.png" alt="LocAvatar NVIDIA Windows App - Live Avatar Vidu S3 (EN)" width="440" /> | <img src="docs/images/desktop-win-h3-en.png" alt="LocAvatar NVIDIA Windows App - Live Avatar Realita H3 (EN)" width="440" /> |
| **Live Try-On (`WearAct-480p` · Higgsfield Preset · RTX 4090)** | **Live Swap (`Loxi-Edit` · Higgsfield Preset · RTX 4090)** |
| <img src="docs/images/desktop-win-tryon-en.png" alt="LocAvatar NVIDIA Windows App - Live Try-On WearAct (EN)" width="440" /> | <img src="docs/images/desktop-win-swap-en.png" alt="LocAvatar NVIDIA Windows App - Live Swap Loxi-Edit (EN)" width="440" /> |

| Model Management & NVIDIA GPU Detection (`Settings → Models`) |
| :---: |
| <img src="docs/images/desktop-win-models-en.png" alt="LocAvatar NVIDIA Windows App - Model Management and GPU Detection (EN)" width="580" /> |

</details>

#### 安装与使用说明（NVIDIA Windows `v1.0.1`）

1. **安装显卡驱动**：确认 Windows 10/11（x64）已安装官方 **NVIDIA Game Ready 或 Studio 驱动 570+**（CUDA 12.8+）。无需安装 Python、CUDA Toolkit 或 FFmpeg。
2. **下载发布文件**：前往 [GitHub Release `v1.0.1`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) 将以下 5 个文件下载至同一目录（为满足 GitHub 单文件 2 GiB 上限，`cu128` 配套运行库拆分为 `-cuda.zip` 与 `-torch.zip` 两个压缩包）：
   - [`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar.NVIDIA_1.0.1_x64-setup.exe)（`414.3 MiB`，SHA-256：`A761765025F791E4E3826B33B48B969E150E9AA1E3E6F838678DF2E9A79D563F`）
   - [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-cuda.zip)（`1,836.8 MiB`，SHA-256：`AEEF5057993C5FA37B8603DF4E790EC6A44765526BD0F3A695FC018CA7C10CE1`）
   - [`LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/LocAvatar-NVIDIA-Runtime-v1.0.1-cu128-torch.zip)（`892.2 MiB`，SHA-256：`9A12CDB1765D2B2B2B866A393592009007F32D49FB5979E62B7E43EFC1F2B630`）
   - [`Install-LocAvatar-NVIDIA.ps1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA.ps1) 与 [`Install-LocAvatar-NVIDIA-Runtime.ps1`](https://github.com/locraftapp/locavatar/releases/download/v1.0.1/Install-LocAvatar-NVIDIA-Runtime.ps1)
3. **安装应用与配套运行库**（未签名直发包，若弹出 Windows SmartScreen 提示，核对 SHA-256 后点击「更多信息 → 仍要运行」即可）：
   - **方式一（推荐 · 一键校验安装）**：在下载目录打开 PowerShell 运行：
     ```powershell
     .\Install-LocAvatar-NVIDIA.ps1 `
       -InstallerSha256 'A761765025F791E4E3826B33B48B969E150E9AA1E3E6F838678DF2E9A79D563F' `
       -CudaRuntimeSha256 'AEEF5057993C5FA37B8603DF4E790EC6A44765526BD0F3A695FC018CA7C10CE1' `
       -TorchRuntimeSha256 '9A12CDB1765D2B2B2B866A393592009007F32D49FB5979E62B7E43EFC1F2B630'
     ```
   - **方式二（双击安装 + 展开运行库）**：双击 `LocAvatar.NVIDIA_1.0.1_x64-setup.exe`（默认安装至 `%LOCALAPPDATA%\LocAvatar NVIDIA`，不修改系统 `PATH`），再执行 `.\Install-LocAvatar-NVIDIA-Runtime.ps1` 将 `-cuda.zip` 与 `-torch.zip` 两个配套运行库校验展开至 `%LOCALAPPDATA%\LocAvatar NVIDIA\resources\win-nvidia\`。
4. **启动与模型配置**：从「开始」菜单启动 **LocAvatar NVIDIA**（本地后端使用端口 `18894`，数据目录为 `%APPDATA%\LocAvatar NVIDIA`）。
   - 启动时自动完成 NVIDIA 显卡架构、显存、驱动版本与 `cu128` 运行库探测；
   - 首次使用可在首启引导或 **设置 → 模型管理** 在线下载核心权重（支持断点续传与 SHA-256 校验）；
   - 若本地已有权重目录，点「稍后」进入应用并在 **设置 → 模型管理** 分别指定 `avatar-mini-int4`、`SenseNova-Realita-V1.0-Comfyui`、`wearact-480p-fp8` 与 `Loxi-Edit-FP8` 目录即可秒扫复用。
5. **体验全部 4 大功能**：
   - **实时数字人**：支持 **Vidu S3 Avatar Mini** 与 **SenseNova-Realita (H3)** 一键切换，上传任意竖屏人像、选择分辨率档位（`288`/`384`/`480`/`640` + 可选 `2× 超分` NanoVSR），支持「文字」与「语音」双模式对话（内置 10 组中英文 MOSS-TTS 音色与零样本克隆）。
   - **实时换衣（`WearAct-480p`）**：直接点击内置 **Higgsfield 复古沙发换装 · 黑色印花 T 恤**（或 **舞蹈室上装换衣**）预设，或自行上传 MP4/MOV 视频与服装图，点击「开始换衣」或「启动实时流」（支持 **OBS Clean Feed** 独立窗口与推流中热换装，RTX 4090 `480×832` 实测稳态 ~23–27 fps）。
   - **实时换人（`Loxi-Edit`）**：直接点击内置 **Higgsfield 都市时尚走秀** 预设，或上传任意驱动视频与目标人物图，点击「开始换人」即可零提示词实时换人（RTX 4090 `480×832` 实测稳态 ~24–28 fps）。

### 运行环境与硬件要求

| 类别 | 要求与说明 |
| --- | --- |
| **操作系统** | Windows 10 / Windows 11（64 位 x64），NSIS 安装器内置 Microsoft WebView2 Evergreen 离线包与 Visual C++ x64 运行库。 |
| **显卡与驱动** | 推荐 **NVIDIA RTX 4090（24 GB，`sm_89`）** 或 **RTX 5090（32 GB，`sm_120a` 原生）**；支持 **RTX 4070/4080/5070 Ti/5080（12–16 GB）** 与 **RTX 3090（`sm_86`）** 并会在启动时给出对应提示（WearAct 与 Loxi-Edit 需 `sm_89+` 硬件 FP8）。驱动需官方 **570+**（CUDA 12.8+）。 |
| **磁盘空间** | Vidu S3 Avatar Mini INT4 + MOSS-TTS 约需 **42.5 GB**；可选 SenseVoice ASR + Silero VAD 约 242 MB；可选 **SenseNova-Realita H3** 约 **36 GB**；**WearAct-480p FP8** 约 **6.2 GB**；**Loxi-Edit FP8** 约 **2.8 GB**。 |
| **零 Python 发行版** | 最终用户安装 `v1.0.1` 安装包**无需安装 Python、CUDA Toolkit、LibTorch 或 FFmpeg**。 |
| **源码构建依赖** | 如需自行从源码构建安装包（`.\scripts\build-windows-nvidia-desktop.ps1 -BundleNsis`），需 **Node.js 20/22**、**Rust / Cargo 1.77+**、**VS 2022 C++ Build Tools**、**CUDA Toolkit 12.8+**、**LibTorch 2.7.1+cu128**、**cuDNN 9.10+**、**CMake 3.25+**、**Ninja** 与静态版 **FFmpeg/FFprobe**。 |

<details>
<summary><strong>从源码构建 — NVIDIA Windows 桌面应用与安装包（PowerShell）</strong></summary>

```powershell
# 一键编译多架构原生 CUDA 12.8 引擎、Vite 前端并打包 v1.0.1 NSIS 安装器与双分卷配套运行库 ZIP
.\scripts\build-windows-nvidia-desktop.ps1 -BundleNsis

# 或在源码开发模式下运行（需先将本地引擎编译至 build-win\bin\）
$env:PATH = "D:\path\to\libtorch\lib;C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8\bin;$env:PATH"
$env:LOCAVATAR_MODEL_ROOT = "D:\path\to\models\avatar-mini-int4"
cd apps\desktop
npm install
npm run tauri dev
```

完整打包流程、零依赖验收清单与卸载说明请参阅 [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md)、[AGENTS.md](AGENTS.md) 与 [apps/desktop/README.md](apps/desktop/README.md)。

</details>

### AMD ROCm Windows 桌面应用（`v1.0.0` · 零 Python 一体化安装包）

面向 **AMD RDNA 3 / 3.5 显卡的 Windows 10/11（x64）电脑**，**LocAvatar AMD（`v1.0.0`）** 提供**单文件自包含 NSIS 安装程序（[`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe)，168.1 MB）**，无需在目标机安装 Python、ROCm SDK 或 FFmpeg，即可全本地跑通 4 大核心模型：

- **4 大模型全原生 AMD HIP/ROCm 加速**：**Vidu S3**（`vidu_generate.exe`）、**SenseNova-Realita H3**（纯 Rust 原生 `h3_native` + `h3_stream_daemon.exe`，**彻底消除 Python 依赖**）、**WearAct-480p**（`wearact_native.exe`）、**Loxi-Edit**（`loxi_native.exe`）与 **NanoVSR 2×/4×** 超分。
- **多架构 RDNA 3 / 3.5 Fat Binary（`gfx1100;gfx1101;gfx1102;gfx1151`）**：单包覆盖桌面/工作站 **RX 7600–7900 XTX**、**Radeon PRO W7500–W7900** 与 **Ryzen AI Max（Radeon 8050S / 8060S）**，安装包内已内置精简 ROCm 6.2 DLL、RDNA 3/3.5 Tensile 内核、静态 FFmpeg/FFprobe 与 VC++ 运行库。
- **启动硬件架构检测与分级提示**：通过 `amd_gpu_probe.exe` 自动探测显卡型号、GCN 架构、显存与 HIP 运行时状态，在显存不足（< 16 GB）或不支持硬件（RDNA 2、RDNA 4、NVIDIA/Intel 或未装 Adrenalin 驱动）时给出清晰中英文提示。
- **内置开箱示例**：预置 **WearAct（`dance_01`）** 与 **Loxi-Edit（Higgsfield `05_fashion_walk`）** 示例，下载模型权重后即可一键体验实时换衣与实时换人。

#### AMD Windows 桌面应用实测截图（中文）

| 实时数字人（`Vidu S3 / Realita H3`） | 实时换衣（`WearAct-480p` · AMD 8060S 实测生成） |
| :---: | :---: |
| <img src="docs/images/desktop-amd-avatar-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时数字人（中文）" width="440" /> | <img src="docs/images/desktop-amd-tryon-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时换衣（中文）" width="440" /> |
| **实时换人（`Loxi-Edit` · AMD 8060S 实测生成）** | **模型管理与 AMD 显卡架构检测（`设置 → 模型管理`）** |
| <img src="docs/images/desktop-amd-swap-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 实时换人（中文）" width="440" /> | <img src="docs/images/desktop-amd-models-zh.png" alt="LocAvatar AMD Windows 桌面应用 - 模型管理（中文）" width="440" /> |

<details>
<summary><strong>展开查看英文界面截图（AMD Windows App English UI）</strong></summary>

| Live Avatar (`Vidu S3 / Realita H3`) | Live Try-On (`WearAct-480p` · Real AMD 8060S Output) |
| :---: | :---: |
| <img src="docs/images/desktop-amd-avatar-en.png" alt="LocAvatar AMD Windows App - Live Avatar (EN)" width="440" /> | <img src="docs/images/desktop-amd-tryon-en.png" alt="LocAvatar AMD Windows App - Live Try-On WearAct (EN)" width="440" /> |
| **Live Swap (`Loxi-Edit` · Real AMD 8060S Output)** | **Model Management & AMD GPU Detection (`Settings → Models`)** |
| <img src="docs/images/desktop-amd-swap-en.png" alt="LocAvatar AMD Windows App - Live Swap Loxi-Edit (EN)" width="440" /> | <img src="docs/images/desktop-amd-models-en.png" alt="LocAvatar AMD Windows App - Model Management (EN)" width="440" /> |

</details>

#### AMD 显卡架构支持与启动检测分级

| 架构代号 | 典型支持显卡 | 显存 / 统一内存 | 启动检测状态与推荐运行模型 |
| --- | --- | --- | --- |
| **`gfx1151`**（RDNA 3.5） | Ryzen AI Max（`Radeon 8060S / 8050S`） | 显存池 ≥ 16 GB（推荐 32–96 GB） | **完全支持** — 全部 4 大模型（`Vidu S3`、`Realita H3`、`WearAct-480p`、`Loxi-Edit`） |
| **`gfx1100`**（RDNA 3） | RX 7900 XTX（24 GB）、RX 7900 XT（20 GB）、RX 7900 GRE（16 GB）、PRO W7900 / W7800 | 16–48 GB | **完全支持** — 全部 4 大模型 |
| **`gfx1101`**（RDNA 3） | RX 7800 XT（16 GB）、PRO W7700（16 GB）、RX 7700 XT（12 GB） | 12–16 GB | 16 GB：**完全支持** · 12 GB：**显存受限提示**（推荐优先使用 `Loxi-Edit` / `WearAct`） |
| **`gfx1102`**（RDNA 3） | RX 7600 XT（16 GB）、RX 7600（8 GB） | 8–16 GB | 16 GB：**完全支持** · 8 GB：**显存受限提示**（可流畅运行 `Loxi-Edit` 约 8.2 GiB，S3/H3 可能显存不足） |
| **`gfx1030` / `gfx12xx` / 非 AMD** | RX 6000（RDNA 2）、RX 9000（RDNA 4）、NVIDIA / Intel | — | **不兼容警示**（RDNA 2 缺少 WMMA 指令；RDNA 4 需 ROCm 6.4+；NVIDIA 显卡请改用 CUDA 专版） |

#### 安装与使用说明（AMD Windows `v1.0.0`）

1. **安装显卡驱动**：确认 Windows 10/11（x64）已安装最新 **AMD Software: Adrenalin Edition** 官方驱动。无需安装 ROCm SDK、Python 或 FFmpeg。
2. **一键安装应用**：前往 [GitHub Release `v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0) 下载并双击运行 [`LocAvatar.AMD_1.0.0_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar.AMD_1.0.0_x64-setup.exe)（未签名直发包，若弹出 Windows SmartScreen 提示，核对 SHA-256 后点击「更多信息 → 仍要运行」即可）。默认安装至 `%LOCALAPPDATA%\LocAvatar AMD`，不修改系统 `PATH`。
3. **下载或指定模型权重**：从「开始」菜单启动 **LocAvatar AMD**，在首启引导或「设置 → 模型管理」在线下载（断点续传 + SHA-256 校验），或直接指定已有本地模型目录。
4. **四大功能快速上手**：在「实时数字人」自由切换 `Vidu S3` / `Realita H3`，在「实时换衣」一键体验内置 `dance_01`，在「实时换人」一键体验内置 Higgsfield `05_fashion_walk`。

<details>
<summary><strong>从源码一键打包 AMD Windows NSIS 安装包（PowerShell）</strong></summary>

```powershell
# 自动编译全部 4 个多架构 RDNA 3/3.5 引擎（gfx1100;gfx1101;gfx1102;gfx1151），
# 暂存最小 ROCm 6.2 DLL + Tensile 内核 + 静态 FFmpeg/FFprobe + VC++ 运行库，
# 输出 apps\desktop\src-tauri\target\release\bundle\nsis\LocAvatar AMD_1.0.0_x64-setup.exe
.\scripts\build-windows-amd-desktop.ps1 -BundleNsis
```

完整 Windows 安装包打包规范与避坑指南请参阅 [AGENTS.md](AGENTS.md)。

</details>

### macOS Apple Silicon 桌面应用（`v1.0.0` · 零 Homebrew Swift MLX DMG）

在 **macOS 14+（Apple Silicon M 系列芯片）** 上，**LocAvatar（`LocAvatar_1.0.0_aarch64.dmg`，`87 MiB`）** 通过**纯原生 Swift + `mlx-swift` Metal** 跑通全部 4 个核心视频模型，安装包与运行期**零 Python、零 PyTorch、零 CUDA、零 Homebrew 依赖**：

- **零 Homebrew 自包含安装包**：应用包内置单一 35 MB 纯原生 Swift MLX 二进制（`locavatar-mlx`）+ 2.8 MB Metal Shader 库（`mlx.metallib`）+ 静态编译 arm64 `ffmpeg`/`ffprobe`，统一承载 **Vidu S3 Avatar Mini**、**SenseNova-Realita V1.0 H3**、**WearAct-480p**、**Loxi-Edit** 与 **NanoVSR 2×/4×**；语音链路则由 Rust 原生 ONNX 内置运行 **MOSS-TTS Nano 100M**、**SenseVoice-Small INT8 ASR** 与 **Silero VAD**。
- **开箱内置全部默认示例**：自带默认数字人肖像（支持 **Vidu S3** / **Realita H3** 实时切换）、**WearAct-480p（`dance_01` · 舞蹈室上装换衣）** 与 **Loxi-Edit（Higgsfield `05_fashion_walk` · 都市时尚走秀）** 预设案例，就绪后即可一键实测所有界面功能。
- **24 GB 统一内存友好**：采用 MLX 仿射 INT4/INT8（`g64`）量化、AdaLN 权重折叠（Vidu-S3）、按需释放 `token_refiner` + INT8/INT4 GPU KV Cache（Realita H3），并在数字人、换衣、换人模式间自动接力释放显存。

### 下载与安装（`v1.0.0`）

| 安装包 | 架构与系统要求 | 体积 | 下载地址 |
| --- | --- | ---: | --- |
| **LocAvatar macOS 安装镜像（`.dmg`）** | Apple Silicon（`arm64`）· macOS 14+ · 零 Python / 零 Homebrew | `87 MiB` | [LocAvatar_1.0.0_aarch64.dmg](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg) · [SHA-256](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg.sha256) |

1. 前往 Release [`v1.0.0`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.0) 下载 [`LocAvatar_1.0.0_aarch64.dmg`](https://github.com/locraftapp/locavatar/releases/download/v1.0.0/LocAvatar_1.0.0_aarch64.dmg)，双击挂载镜像并将 **`LocAvatar.app`** 拖入 **`Applications`（应用程序）** 文件夹。
2. 因当前直出安装包尚未经过 Apple 公证，如首次打开出现 Gatekeeper 拦截提示，请在终端执行一次清理隔离属性后启动：
   ```bash
   xattr -cr /Applications/LocAvatar.app
   open /Applications/LocAvatar.app
   ```
3. 启动后在 **`设置 → 模型管理`** 中直接一键下载我们预量化的 Apple Silicon MLX 专用权重仓库（支持断点续传与 SHA-256 校验），或指定已有本地 MLX 目录（推荐 **24 GB+ 统一内存**；16 GB 机型可流畅运行 Vidu-S3 Q4 `288×480` 与 WearAct-480p INT4）：
   - **Vidu S3 Avatar Mini MLX（`21.35 GB`）**：[`locraftapp/vidu-s3-avatar-mini-mlx`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-mlx)
   - **SenseNova-Realita H3 MLX（`35.60 GB`）**：[`locraftapp/h3-realtime-mlx`](https://huggingface.co/locraftapp/h3-realtime-mlx)
   - **WearAct-480p MLX（`4.34 GB`）**：[`locraftapp/wearact-480p-mlx`](https://huggingface.co/locraftapp/wearact-480p-mlx)
   - **Loxi-Edit MLX（`3.19 GB`）**：[`locraftapp/loxi-edit-mlx`](https://huggingface.co/locraftapp/loxi-edit-mlx)

### macOS Apple Silicon 桌面应用实测截图（中文界面）

| 实时数字人（`Vidu S3 / Realita H3` · Swift MLX） | 实时换衣（`WearAct-480p` · Apple M5 Pro 实测生成） |
| :---: | :---: |
| <img src="docs/images/desktop-macos-avatar-zh.png" alt="LocAvatar macOS 桌面应用 - 实时数字人（中文）" width="440" /> | <img src="docs/images/desktop-macos-tryon-zh.png" alt="LocAvatar macOS 桌面应用 - 实时换衣（中文）" width="440" /> |
| **实时换人（`Loxi-Edit` · Apple M5 Pro 实测生成）** | **模型管理（`设置 → 模型管理` · 18/18 已就绪）** |
| <img src="docs/images/desktop-macos-swap-zh.png" alt="LocAvatar macOS 桌面应用 - 实时换人（中文）" width="440" /> | <img src="docs/images/desktop-macos-models-zh.png" alt="LocAvatar macOS 桌面应用 - 模型管理（中文）" width="440" /> |

<details>
<summary><strong>查看英文界面实测截图（macOS Apple Silicon App English UI）</strong></summary>

| Live Avatar (`Vidu S3 / Realita H3` · Swift MLX) | Live Try-On (`WearAct-480p` · Real M5 Pro Output) |
| :---: | :---: |
| <img src="docs/images/desktop-macos-avatar-en.png" alt="LocAvatar macOS App - Live Avatar (EN)" width="440" /> | <img src="docs/images/desktop-macos-tryon-en.png" alt="LocAvatar macOS App - Live Try-On WearAct (EN)" width="440" /> |
| **Live Swap (`Loxi-Edit` · Real M5 Pro Output)** | **Model Management (`Settings → Models` · 18/18 Ready)** |
| <img src="docs/images/desktop-macos-swap-en.png" alt="LocAvatar macOS App - Live Swap Loxi-Edit (EN)" width="440" /> | <img src="docs/images/desktop-macos-models-en.png" alt="LocAvatar macOS App - Model Management (EN)" width="440" /> |

</details>

### Apple M5 Pro（24 GB 统一内存）纯原生 Swift MLX 应用内实测汇总

全部 4 个核心模型已在 `LocAvatar.app` 内完成端到端真机验证（零 Python、零 Homebrew，`locavatar-desktop` / `locavatar-mlx` / `ffmpeg` / `ffprobe` 的 `otool -L` 仅链接 macOS 系统框架）：

| 功能 / 模型 | 量化与推理栈 | 输出分辨率 | 实测速度 | 峰值统一内存 |
| --- | --- | --- | ---: | ---: |
| **实时数字人 · Vidu S3** | Swift MLX Q4 折叠 + LightVAE + 2× NanoVSR | `288×512` 实时 / `576×960`（`2×`） | **2.63 fps** 实时（`2.39 fps` `2×`） | **11.38 GiB** |
| **实时数字人 · Realita H3** | Swift MLX Q4 DiT + Qwen3-VL 32B Q4 + FAST8 + INT8 KV | `288×512` 实时 / `576×960`（`2×`） | **1.43 fps** 实时（`0.81 fps` `2×`） | **19.52 GiB** |
| **实时换衣 · WearAct-480p** | Swift MLX INT4（`g64`，`3.50 GiB`）+ LightVAE 64-ch | `480×832`（`dance_01`） | **1.43 fps** 稳态（`1.13 fps` 端到端） | **8.67 GiB** |
| **实时换人 · Loxi-Edit** | Swift MLX INT8（`g64`）+ LightVAE 24-ch + CAS `0.38` | `384×672 → 480×832`（`05_fashion_walk`） | **1.33 fps** 稳态（`0.97 fps` 端到端） | **14.15 GiB** |

<details>
<summary><strong>源码编译与 DMG 打包（纯 Swift MLX · 零 Homebrew）</strong></summary>

```bash
# 编译环境要求：Apple Silicon Mac（macOS 14+）、Swift 6+、Rust、Node.js 20+
# 自动获取静态 arm64 ffmpeg/ffprobe、校验零 Homebrew 动态库依赖并打包 .app 与 .dmg（含 .sha256）：
./scripts/build-macos-mlx-desktop.sh
open apps/desktop/src-tauri/target/release/bundle/macos/LocAvatar.app
```

完整的 Swift MLX 命令行用法、模型离线量化与详细性能测试数据请参阅 [docs/MACOS_MLX.md](docs/MACOS_MLX.md)。

</details>

---

## 三引擎性能表现

### 1. RTX 5090 三引擎同规格对照（`480×640` → `960×1280`，2× NanoVSR）

基于上述中英文 6 段完整对话回复实测均值（24 fps 即为实时线）：

| 引擎 | 量化与解码栈 | `480×2` 实测吞吐 | `480` 1× 基础速度 | 首帧 TTFF | 峰值显存 | 运行模式 |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Vidu S3** | Avatar Mini INT4 · MXFP8 双常驻 + Sage + 2× NanoVSR | **29.7 fps**（CLI `34.2 fps`） | **33.1+ fps** | 2.30 s | 30.4 GiB（CLI `18.1 GiB`） | 流式实时（`--live-worker`） |
| **SenseNova-Realita H3** | SVDQuant-r32 NVFP4（W4A4 TC）+ **Sol-H3 24L VAE** + 2× NanoVSR | **21.1 fps** | **29.0 fps**（稳态 **29.5**） | **1.25 s** | **24.3 GiB** | 17 帧因果流式 |
| **原版 H3（Pi-H3 2-step）** | Ref2VA NVFP4 + Pi-H3 1.5 2-step DWD + Sol-H3 24L + 2× NanoVSR | 10.5 fps | 12.1 fps | 整段生成 | **22.2 GiB** | 整段非因果 |

### 2. SenseNova-Realita H3 三档 Video VAE 单变量对比（RTX 5090，6 组官方用例 5 秒均值）

同一 SVDQuant-r32 NVFP4 DiT、同一 4-bit Qwen3-VL-32B 条件缓存与同一驱动音频，仅切换 Video VAE：

| 短边 | Video VAE 方案 | 5 秒生成耗时 | 端到端 / 稳态 FPS | VAE 耗时 | 峰值显存（均值） | 清晰度（Lap / Ten） |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **384** | FAST8（8L，CAS 0.42） | 4.41 s | 28.14 / **28.68 fps** | 0.71 s | 23.54 GiB | 637.7 / 581 |
| **384** | **Sol-H3（24L 非因果，CAS 0.25）** | **4.60 s** | **26.95 / 27.56 fps** | **1.31 s** | 26.33 GiB | **747.5 / 689** |
| **384** | Full 36L（FP8+Sage，CAS 0.28） | 5.23 s | 23.70 / 24.16 fps | 2.89 s | 24.67 GiB | 821.0 / 639 |
| **480** | FAST8（8L，CAS 0.42） | 5.45 s | 22.78 / **23.47 fps** | 1.21 s | 24.59 GiB | 514.2 / 462 |
| **480** | **Sol-H3（24L 非因果，CAS 0.25）** | **5.87 s** | **21.14 / 21.71 fps** | **2.28 s** | 27.07 GiB | **629.3 / 569** |
| **480** | Full 36L（FP8+Sage，CAS 0.28） | 6.60 s | 18.78 / 19.22 fps | 4.47 s | 24.90 GiB | 650.7 / 527 |
| **512** | FAST8（8L，CAS 0.42） | 6.20 s | 20.02 / 20.56 fps | 1.75 s | 25.37 GiB | 532.8 / 472 |
| **512** | **Sol-H3（24L 非因果，CAS 0.25）** | **6.61 s** | **18.77 / 19.21 fps** | **2.63 s** | 28.09 GiB | **650.3 / 578** |
| **512** | Full 36L（FP8+Sage，CAS 0.28） | 8.11 s | 15.29 / 15.57 fps | 6.31 s | 25.93 GiB | 687.8 / 541 |

### 3. RTX 4090（`sm_89`，22.5 GiB）全量官方评测实测汇总（648 / 648 零 OOM）

单卡 **NVIDIA GeForce RTX 4090**（`sm_89`，23,028 MiB）完整跑通 **18 组官方用例 × 12 档尺寸 = 648 条 5 秒视频**（零 OOM）+ 6 用例 `384/480/512` 三档 VAE 对比 + `locavatar-char-01` 实时双语对比：

| 尺寸 | Vidu S3（216/216 均值） | Realita H3 FAST8（216/216 均值） | 原版 H3 + Pi-H3 2-step DWD（216/216 均值） |
| --- | ---: | ---: | ---: |
| **`288`** / **`288+2x`** | **26.68** / **24.29 fps**（`17.1 GiB`） | 稳态 **18.64** / ~16.5 fps（`19.1 GiB`） | **24.54** / **21.20 fps**（`14.8 GiB`） |
| **`384`** / **`384+2x`** | **16.61** / **14.83 fps**（`17.9 GiB`） | **12.23** / **10.70 fps**（`19.8 GiB`） | **15.09** / **12.83 fps**（`17.0 GiB`） |
| **`480`** / **`480+2x`** | 10.38 / 9.03 fps（`14.2–15.7 GiB`） | **11.29** / **9.36 fps**（`20.8 GiB`） | 9.40 / 8.02 fps（`19.0 GiB`） |
| **`512`** / **`512+2x`** | 9.43 / 8.05 fps（`14.7–16.4 GiB`） | **10.09** / **8.32 fps**（`21.5 GiB`） | 8.09 / 6.92 fps（`18.9 GiB`） |
| **`544`** / **`640`** / **`768`** | **8.18** / 5.69 / 3.82 fps（`15.2–17.0 GiB`） | 稳态 **8.86** / **6.26** / **4.35 fps**（`22.4 GiB`） | 7.01 / 4.46 / 3.04 fps（`17.2–18.7 GiB`） |

- **RTX 4090 `locavatar-char-01` 实时对比实测**：
  - `288×2`（`576×768`）：Vidu S3 纯流式 **24.57 fps**（含未压缩 RGB 落盘 `18.69 fps`，TTFF `2.6–4.9s`，`21.5 GiB`）；Realita H3（Sol-24L）1× 稳态 **21.5 fps** / 2× **12.82 fps**（TTFF **1.99s**，`20.0 GiB`）。
  - `384×2`（`768×1024`）：Vidu S3 纯流式 **15.63 fps**（含落盘 `12.37 fps`，TTFF `4.2–6.5s`，`22.5 GiB`）；Realita H3（Sol-24L）1× 稳态 **16.8 fps** / 2× **8.86 fps**（TTFF **2.34s**，`21.9 GiB`）。
- **RTX 4090 Sol-H3（24L）vs Full 36L VAE**（6 组官方用例均值）：Sol-24L 解码提速 **2.03×–2.50×**（`384`: `2.78s` vs `5.64s`、`480`: `4.35s` vs `9.06s`、`512`: `4.65s` vs `11.63s`），且 Tenengrad 清晰度更高（`638/606/599` vs `580/571/563`）。
- **24 GB 显存 `--cache-backbone-bf16` 重要提示**：在 RTX 4090（22–24 GB）上，**实时 `--live-worker` 切勿传 `--cache-backbone-bf16`**（14 GiB BF16 Backbone + 9.5 GiB INT8 Refiner > 23.5 GiB 会触发 Unified Memory 频繁换页，导致帧率腰斩：`288×2` `24.57 → 13.61 fps`、`384×2` `15.63 → 8.88 fps`），离线批处理 `>=480` 也会 OOM；改用紧凑的 `--sage-attention all`（~15 GiB）即可提速近 2 倍且零 OOM。同时 24 GB 卡**禁止传 `--cache-refiner-bf16`**（~19 GiB）。详见 [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md) 与 [docs/VIDU_S3.md](docs/VIDU_S3.md)。
- **Vidu S3 低尺寸稳定性说明（`<= 480`）**：Vidu S3 的 Backbone 在 `--avatar-size` 的 **1/2 尺寸**运行（`288`/`384`/`480` 对应 Backbone `144`/`192`/`240`，远低于官方 `384`/`512` Backbone 训练面积），在低尺寸下可能出现背景轻微晃动或第 7 个 chunk（`f=73`）KV 滑窗边界背景漂移（与官方 PyTorch Vidu-S3 行为完全一致）。实时待机已统一改为单 seed 3.0s 往返无缝循环（`pingpong`）消除跨 seed 跳变；`<= 480` 低尺寸实时更推荐使用 **SenseNova-Realita H3**，**Vidu S3** 推荐在 `>= 640 / 768` 档位使用以获得最稳背景。

### 4. Vidu S3 分辨率扩展与多卡性能摘要

| 显卡与引擎 | 基础 → 输出分辨率 | 热态吞吐 | 关键配置说明 |
| --- | --- | ---: | --- |
| **RTX 5090 · Vidu S3** | `384×640` → **`768×1280`** (2×) | **40.66 fps**（`1.69× 实时`） | MXFP8 + Sage + NanoVSR（`VIDU_FAST_CUDNN=1` 可达 `42.19 fps`） |
| **RTX 5090 · Vidu S3** | `480×800` → **`960×1600`** (2×) | **26.99 fps**（`1.12× 实时`） | 基础 1× `33.09 fps`；`512×864` 2× 为 `22.90 fps` |
| **RTX 4090 · Vidu S3** | `288×384` → **`576×768`** (2×) | **24.57 fps**（`1.02× 实时`） | INT4/INT8 紧凑常驻 `--live-worker` + Sage（18 用例批处理均值 `24.29 fps`） |
| **RTX 4090 · Realita H3** | `288×384`（因果流式） | **21.5 fps**（`Sol-24L`）/ **18.6 fps**（`288×512`） | SM89 W4A8 INT8/FP8 TC + 三级锁页内存异步 DMA（溢存提速 **3.65×**） |
| **4× RTX 2080 Ti · Vidu S3** | `288×480` → **`576×960`** (2×) | **16.17 fps** | `--pipeline` 4 卡并发流水线 |

- **语音链路（RTX 5090）**：**ASR**（`SenseVoice-Small-INT8`，CPU 4 线程）4.8 秒音频仅 **71.4 ms**（~67× 实时）；**TTS**（`MOSS-TTS-Nano-100M`，CUDA）约 **4.5× 实时**，原生 48 kHz 立体声输出。
- 完整基准测试方法与多卡复现文档：[docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md)。

---

## 实时全链路工作流

```mermaid
flowchart LR
    Browser["浏览器麦克风与 Web UI"] -->|WebRTC / WebSocket| Bridge["Python 媒体桥接服务"]
    Bridge --> VAD["Silero VAD（0.4s 静音断句）"]
    VAD --> ASR["SenseVoice-Small-INT8（ASR）"]
    ASR --> LLM["内置回复 / OpenAI 兼容 LLM"]
    LLM --> TTS["MOSS-TTS-Nano-100M（48kHz CUDA）"]
    TTS -->|驱动语音| Engine{"双视频生成引擎"}
    Engine -->|Vidu S3| S3["vidu_generate --live-worker（0.5s 窗口）"]
    Engine -->|Realita H3| H3["h3_stream_daemon（17 帧因果流式）"]
    S3 --> SR["NanoVSR 2× GPU 实时超分"]
    H3 --> SR
    SR -->|RGB24 + 48kHz PCM| Bridge
    Bridge -->|平滑交叉淡入 & 毫秒打断| Browser
```

- **毫秒级抢话打断与无缝过渡**：用户在数字人说话途中开口时，于下一个流式窗口边界协作式取消当前渲染并平滑切回待机循环。
- **免重启切换音色与双引擎**：切换 TTS 音色保持视频引擎常驻显存；同时部署双引擎时支持在 Web 界面直接切换 **Vidu S3** 与 **SenseNova-Realita H3**。

---

## 快速上手

为保持首页简洁，详细环境准备、编译参数、模型清单、多卡与 RTX 4090 指南已整理至独立文档，也可直接展开下方折叠栏复制命令：

- **Vidu S3 完整使用指南**：[docs/VIDU_S3.md](docs/VIDU_S3.md) · [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md)
- **SenseNova-Realita（H3）完整使用指南**：[docs/H3_REALITA.md](docs/H3_REALITA.md) · [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md)
- **WearAct-480p 实时视频换衣指南**：[engines/nvidia/wearact/README.md](engines/nvidia/wearact/README.md) · [HF `locraftapp/wearact-480p-fp8`](https://huggingface.co/locraftapp/wearact-480p-fp8)

<details>
<summary><strong>快速上手 — Vidu S3（模型下载、编译与 CLI）</strong></summary>

```bash
# 1. 下载 Vidu S3 + 共享 ASR/TTS/VAD 模型包
huggingface-cli download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4

# 2. 编译（RTX 4090 请将 cuda_arch 改为 89）
python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128
torch_root=$(.venv/bin/python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cmake -S . -B build-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_BUILD_VIDU_S3=ON -DLOCAVATAR_BUILD_H3=OFF \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$torch_root/../nvidia/cudnn"
cmake --build build-sm120 --target vidu_generate vidu_validate -j "$(nproc)"

# 3. 运行 5 秒 CLI 生成（RTX 5090 768x1280 达 40.66 fps）
build-sm120/bin/vidu_generate \
  --model-root models/avatar-mini-int4 --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration --seed 42 \
  --weight-cache runs/weight-cache --cache-backbone-mxfp8 --cache-refiner-mxfp8 --sage-attention all \
  --nanovsr models/avatar-mini-int4/upscale_models/nanovsr_644k_x4.safetensors --upscale 2 \
  --output output.mp4
```

更多 RTX 4090、Blackwell NVFP4 与多卡配置详见 [docs/VIDU_S3.md](docs/VIDU_S3.md)。

</details>

<details>
<summary><strong>快速上手 — SenseNova-Realita V1.0 H3（模型下载、编译与 CLI）</strong></summary>

```bash
# 1. 下载 H3 Realtime 模型包（含 SenseNova-Realita V1.0 与原版 H3 Pi2 DWD；跳过旧版 25.3 GiB INT8 Qwen3-VL）
huggingface-cli download locraftapp/h3-realtime \
  --local-dir models/h3-realtime \
  --exclude "text_encoders/*int8_convrot*"

# 2. 独立编译 H3 引擎（无需 LibTorch；RTX 4090 将 cuda_arch 改为 89）
cmake -S . -B build-sm120-h3 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_BUILD_VIDU_S3=OFF -DLOCAVATAR_BUILD_H3=ON -DLOCAVATAR_BUILD_TESTS=OFF
cmake --build build-sm120-h3 --target h3_stream_daemon h3_generate h3_decode -j "$(nproc)"

# 3. 运行流式 RefA2V（--vae fast8 追求最高帧率，--vae sol24 获得 24 层 36L 级画质）
.venv/bin/python engines/nvidia/h3/scripts/h3_run.py \
  --models models/h3-realtime --mode streaming --variant nvfp4-auto \
  --vae sol24 --force-vae --schedule euler --sampler renoise --steps 4 --video-shift 5.0 \
  --image assets/demo/avatar_example_image.png --driving-audio assets/demo/avatar_example_audio.wav \
  --prompt "<Picture 1> Fixed tripod close-up portrait speaking naturally to the camera, no subtitles." \
  --width 480 --height 640 --frames 124 --out runs/h3-stream
```

更多 RefA2VA、离线量化脚本及 RTX 4090 参数详见 [docs/H3_REALITA.md](docs/H3_REALITA.md)。

</details>

<details>
<summary><strong>快速上手 — 实时语音 Web Demo（双引擎通用）</strong></summary>

```bash
# 安装 Python 桥接依赖并构建前端（Node.js 22+）
.venv/bin/python -m pip install -r apps/web/server/vidu_live_requirements.txt
(cd apps/web && npm ci && npm run build)

# 启动 Vidu S3 实时 Demo：
ENGINE="$PWD/build-sm120/bin/vidu_generate" MODELS="$PWD/models/avatar-mini-int4" VENV="$PWD/.venv" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894 --weight-cache runs/weight-cache

# 启动 SenseNova-Realita H3 实时 Demo（同时提供双引擎二进制时支持网页内切换）：
ENGINE="$PWD/build-sm120-h3/bin/h3_stream_daemon" \
H3_MODELS="$PWD/models/h3-realtime" \
MODELS="$PWD/models/avatar-mini-int4" VENV="$PWD/.venv" \
  apps/web/run-h3-demo.sh --host 0.0.0.0 --port 8894
```

</details>

<details>
<summary><strong>快速上手 — WearAct-480p 实时视频换衣（编译、CLI 与 Web Demo）</strong></summary>

```bash
# 1. 下载预量化 FP8 + LightVAE 权重包（总计 5.8 GiB）
huggingface-cli download locraftapp/wearact-480p-fp8 --local-dir models/wearact-480p-fp8

# 2. 独立编译纯 C++20/CUDA 12.8 原生引擎（零 Python / 零 LibTorch；RTX 4090 将 arch 改为 89）
cudnn_root=$(.venv/bin/python -c 'import nvidia.cudnn; print(list(nvidia.cudnn.__path__)[0])')
cmake -S engines/nvidia/wearact/native -B build-wearact-sm120 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=120 -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build build-wearact-sm120 --target wearact_native -j "$(nproc)"

# 3. 预编码换衣提示词（每个新提示词仅需运行一次，需 Wan2.2-TI2V-5B 的 UMT5-XXL 权重）
.venv/bin/python engines/nvidia/wearact/encode_prompt.py \
  --base-dir models/Wan2.2-TI2V-5B \
  --prompt "Replace the person's top with the jacket in [image1], preserving face, pose, and background." \
  --out runs/wearact_cond.safetensors

# 4. 运行 35.5 FPS 流式换衣 CLI（RTX 5090 480x832，显存 10.69 GiB）
LD_LIBRARY_PATH="$cudnn_root/lib:$LD_LIBRARY_PATH" \
./build-wearact-sm120/bin/wearact_native \
  --dit models/wearact-480p-fp8/wearact-480p-fp8-e4m3.safetensors \
  --vae-enc models/wearact-480p-fp8/wan22_vae_encoder_bf16.safetensors \
  --vae-dec models/wearact-480p-fp8/lightvae_wan22_64ch_decoder.safetensors \
  --cond runs/wearact_cond.safetensors \
  --input-video input.mp4 --ref-image garment.png --out-mp4 output.mp4

# 5. 启动实时换衣交互 Web Demo（打开 http://127.0.0.1:8894/?mode=tryon）
(cd apps/web && npm ci && npm run build)
WEARACT_FP8_DIR="$PWD/models/wearact-480p-fp8" \
WEARACT_BASE_DIR="$PWD/models/Wan2.2-TI2V-5B" \
PORT=8894 apps/web/run-wearact-demo.sh
```

更多 FP8 导出脚本（`export_fp8.py`）与 PyTorch/Triton 对照验证说明见 [engines/nvidia/wearact/README.md](engines/nvidia/wearact/README.md)。

</details>

---

## 平台支持

| 平台 | 推理后端 | 当前状态 |
| --- | --- | --- |
| **Linux** | NVIDIA CUDA（`sm_75` / `sm_89` / `sm_120`） | **已支持**（Vidu S3 + SenseNova-Realita H3 + WearAct-480p + Loxi-Edit，CLI、Web Demo 与多卡） |
| **Windows（NVIDIA）** | NVIDIA CUDA（`sm_80` / `sm_86` / `sm_89` / `sm_90` / `sm_120a`） | **已支持（`v1.0.1` 安装包）** — 零 Python NSIS 安装程序（[`LocAvatar.NVIDIA_1.0.1_x64-setup.exe`](https://github.com/locraftapp/locavatar/releases/tag/v1.0.1) + CUDA 12.8 运行库，原生支持 RTX 50 Blackwell 与实时流式换衣），原生本地运行 Vidu S3、Realita H3、WearAct-480p、Loxi-Edit 与 NanoVSR；详见 [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md) |
| **Windows（AMD）** | AMD ROCm / HIP（`gfx1100` / `gfx1101` / `gfx1102` / `gfx1151`） | **已支持（`v1.0.0` 安装包）** — 零 Python 一体化 NSIS 安装程序（`LocAvatar.AMD_1.0.0_x64-setup.exe`），内置精简 ROCm 6.2 与 RDNA 3/3.5 内核本地运行全部 4 大模型；详见 [AGENTS.md](AGENTS.md) |
| **macOS** | Apple Silicon（纯原生 Swift MLX · 零 Python / 零 Homebrew） | **已支持（`v1.0.0` 安装包）** — 自包含 `LocAvatar_1.0.0_aarch64.dmg`，内置统一 Swift MLX 引擎 `locavatar-mlx` 完整支持 Vidu S3、SenseNova-Realita H3、WearAct-480p、Loxi-Edit 与 NanoVSR；详见 [docs/MACOS_MLX.md](docs/MACOS_MLX.md) |

---

## 文档索引

- [docs/JOI_AVATAR.md](docs/JOI_AVATAR.md) — Joi C1-Avatar Turbo 540p 实时与纯 C++20/CUDA 720p ReCaVSR-5B FP8 编译、CLI 与 Web Demo 完整说明
- [docs/VIDU_S3.md](docs/VIDU_S3.md) — Vidu S3 模型下载、编译、CLI、多卡与 Web Demo 完整说明
- [docs/H3_REALITA.md](docs/H3_REALITA.md) — SenseNova-Realita V1.0（H3）编译、Sol-24L/FAST8 VAE、CLI 与 Web Demo 完整说明
- [docs/RTX4090_SYNC_AND_BENCHMARK.md](docs/RTX4090_SYNC_AND_BENCHMARK.md) — RTX 4090（`sm_89`，24 GB）同步部署、三级异步 DMA 与 18 用例评测套件
- [docs/windows-nvidia-engine.md](docs/windows-nvidia-engine.md) · [docs/windows-nvidia-installer.md](docs/windows-nvidia-installer.md) · [AGENTS.md](AGENTS.md) — Windows x64 NVIDIA（`v1.0.1` · CUDA 12.8）/ AMD（`v1.0.0`）原生引擎构建、桌面端运行与 NSIS 打包说明
- [docs/MACOS_MLX.md](docs/MACOS_MLX.md) — macOS Apple Silicon 纯原生 Swift MLX 引擎、`v1.0.0` 零 Homebrew DMG 安装包与 M5 Pro 实测数据
- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) · [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md)

---

## 参考项目与上游模型

LocAvatar 基于并借鉴了以下优秀的开源模型、推理引擎与量化优化项目：

| 类别 | 项目 / 模型 | 在 LocAvatar 中的作用 |
| --- | --- | --- |
| **视频数字人底模** | [Joi C1-Avatar Turbo](https://github.com/Tencent/Joi-C1-Avatar)（[HF](https://huggingface.co/tencent/Joi-C1-Avatar)） | 44 层剪枝 H3 W4A8 ConvRot + TAEH3 + ReCaVSR-5B 720p（`locraftapp/joi-c1-avatar-turbo`，纯 C++/CUDA FP8） |
| | [Vidu S3](https://github.com/shengshu-ai/Vidu-S3)（[HF](https://huggingface.co/GensPI/Vidu-S3)） | 两阶段 Avatar Mini Backbone + Refiner + LightVAE（`locraftapp/vidu-s3-avatar-mini-int4`） |
| | [SenseNova-Realita V1.0](https://github.com/OpenSenseNova/SenseNova-Realita)（[HF](https://huggingface.co/sensenova/SenseNova-Realita-V1.0)） | 4 步因果流式 H3 实时数字人 DiT（`locraftapp/h3-realtime`） |
| | [MiniMax-H3](https://huggingface.co/MiniMaxAI/MiniMax-H3) 与 [Pi-H3 1.5](https://huggingface.co/Lakonik/pi-H3) | H3 基础架构、36L 视频/音频 VAE 及 2 步 DWD 加速适配器 |
| **视频换人** | [Loxi-Edit](https://github.com/Soul-AILab/Loxi-Edit) · [HF](https://huggingface.co/Soul-AILab/Loxi-Edit) · [LightVAE](https://huggingface.co/lightx2v/Autoencoders) | 双阶段 FP8 视频编辑与 24 通道 VAE（`locraftapp/loxi-edit-fp8`） |
| **实时视频换衣** | [WearAct-480p](https://github.com/TaobaoTmall-AlgorithmProducts/WearAct)（[HF](https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p)） | 5B 因果 TokenCat 流式视频换衣 DiT（`locraftapp/wearact-480p-fp8`，纯 C++/CUDA FP8 + 64 通道 LightVAE） |
| **高速视频 VAE** | [Sol-H3-VAE（24L）](https://huggingface.co/Efficient-Large-Model/Sol-H3-VAE) | 24 层非因果移位窗口 H3 视频解码器（`--vae sol24`） |
| | [FastH3（8L）](https://huggingface.co/locraftapp/h3-realtime) 与 [Wan2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) | 8 层流式 H3 解码器（`--vae fast8`）与 Vidu S3 图像编码器 |
| **多模态与语音链路** | [Qwen3-VL-32B](https://huggingface.co/Qwen) 与 [T5Gemma-9B](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it) | 多模态与文本条件编码器（4-bit NVFP4 / INT4） |
| | [MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M) | 本地 48 kHz 流式语音合成与零样本声音克隆 |
| | [SenseVoice-Small](https://github.com/FunAudioLLM/SenseVoice) · [Silero VAD](https://github.com/snakers4/silero-vad) · [wav2vec2](https://huggingface.co/facebook/wav2vec2-base-960h) | 本地双语语音识别、端点检测与音频特征提取 |
| **实时超分** | [NanoVSR](https://github.com/filippawlicki/nanovsr) | 实时 2× / 4× GPU 视频超分辨率 |
| **算子与量化参考** | [CUTLASS](https://github.com/NVIDIA/cutlass) · [FlashAttention](https://github.com/Dao-AILab/flash-attention) · [SageAttention](https://github.com/thu-ml/SageAttention) | Blackwell NVFP4/MXFP8/FP8/INT8 Tensor Core 与量化注意力 |
| | [SVDQuant](https://github.com/mit-han-lab/nunchaku) · [MiniMini-H3-Ref2VA](https://huggingface.co/OrientLuna/MiniMini-H3-Ref2VA) | rank-32 低秩旁路 NVFP4/W4A8 量化与三级锁页内存异步 DMA 架构 |

---

## 许可协议

LocAvatar 明确将**自研推理引擎与应用软件许可**与**第三方预训练模型权重许可**解耦分离：

### 1. LocAvatar 引擎与应用软件（`BUSL-1.1`）

本仓库中所有由 LocAvatar 自研的软件代码——包括 NVIDIA CUDA（`engines/nvidia/*`）、AMD ROCm/HIP（`engines/amd/*`）、Apple Silicon Swift MLX（`engines/swift-mlx/*`）、桌面端应用（`apps/desktop`）、Web Demo（`apps/web`）及构建脚本——均由 **VatarStudio LLC** 以 **[Business Source License 1.1 (`BUSL-1.1`)](LICENSE)** 协议授权（每个版本发布满 4 年后自动转为 **Apache-2.0**；当前版本转换日期为 `2030-12-25`）。

- **个人、学术、评估与小微产品免费商用（`Total Finances < USD $1,000,000`）**：个人非商用、学术科研、任意规模企业的非生产环境评估/基准测试均免费；过去 12 个月总营收、累计融资与年度预算三者最高值低于 **100 万美元** 的个人开发者或公司，可将引擎内嵌于自有终端产品中投入生产（含租用云服务器部署），并享有 60 天超阈缓冲期。
- **需获取商业授权的场景**：财务规模 **≥ 100 万美元** 的企业生产使用、为 ≥ 100 万美元实体提供白标/托管服务，或面向第三方提供通用托管推理 API / 托管算力服务（不限规模），均须向 **VatarStudio LLC** 获取商业授权。
- 商业与企业授权详情请参阅 **[COMMERCIAL.md](COMMERCIAL.md)**，或联系 **[business@locraft.app](mailto:business@locraft.app)**。

### 2. 第三方预训练模型权重与内置开源库

LocAvatar 的 `BUSL-1.1` 协议**仅适用于 LocAvatar 软件代码本身**，不授予任何第三方模型权重或开源库权利；各模型权重均独立遵循原发布方协议：

| 组件 / 模型权重 | 适用协议 | 说明与地域适用范围 |
| --- | --- | --- |
| **Loxi-Edit**、Wan2.1 VAE、LightVAE（24 通道） | **Apache-2.0** | 全球可商用，与 Vidu S3 完全无关（详见 [说明](engines/nvidia/loxi-edit/THIRD_PARTY_NOTICES.md)） |
| **WearAct-480p**、Wan2.2-TI2V-5B、LightVAE（64 通道） | **Apache-2.0** | 全球可商用，与 Vidu S3 完全无关（详见 [说明](engines/nvidia/wearact/THIRD_PARTY_NOTICES.md)） |
| **SenseNova-Realita V1.0**、MiniMax-H3、Pi-H3、Sol-H3-VAE、FastH3 | [MiniMax H3 社区许可](licenses/MINIMAX-H3-LICENSE) | Realita / Sol-H3 上游代码为 Apache-2.0；权重排除 EU/UK/US/KR（除非另获 MiniMax 授权） |
| **Vidu S3 Avatar Mini** 权重及上游衍生素材 | [Vidu S3 社区许可](licenses/VIDU-S3-LICENSE) | *“This product is based on Vidu S3.”* 权重与上游素材排除 EU/UK/US/KR（除非另获生数书面授权） |
| **语音、超分与算子库**（`third_party/`） | MIT / BSD-3-Clause / Apache-2.0 / Gemma ToU | Qwen3-VL（Apache-2.0）、NanoVSR（MIT）、Silero VAD（MIT）、CUTLASS & FlashAttention（BSD-3-Clause）、SageAttention（Apache-2.0）、nlohmann/json（MIT） |

完整法律声明与逐组件条款请参阅 [NOTICE](NOTICE) 与 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

---

## 交流群

| 微信交流群 | Discord 社区（[`discord.gg/Y45E2aj72m`](https://discord.gg/Y45E2aj72m)） |
| :---: | :---: |
| <img src="assets/demo/locavatar%E4%BA%A4%E6%B5%81%E7%BE%A4.JPG" width="240" alt="扫码加入 LocAvatar 微信交流群" /> | <a href="https://discord.gg/Y45E2aj72m"><img src="assets/demo/discord%E4%BA%A4%E6%B5%81%E7%BE%A4.png" width="240" alt="扫码或点击加入 LocAvatar Discord 社区" /></a><br /><a href="https://discord.gg/Y45E2aj72m"><strong>点击加入 LocAvatar Discord →</strong></a> |
