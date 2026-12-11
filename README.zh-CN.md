<div align="center">

# LocAvatar

**基于 Vidu S3 与 SenseNova-Realita（H3）的本地实时交互数字人引擎**

[![Product](https://img.shields.io/badge/官网-locraft.app%2Fzh--cn%2Flocavatar-087db7.svg)](https://locraft.app/zh-cn/locavatar/)
[![Platform](https://img.shields.io/badge/Platform-Linux%20(CUDA)-blue.svg)](docs/LINUX_NVIDIA.md)
[![Windows](https://img.shields.io/badge/Windows-Coming%20Soon-lightgrey.svg)](docs/ARCHITECTURE.md)
[![macOS](https://img.shields.io/badge/macOS-Coming%20Soon-lightgrey.svg)](docs/ARCHITECTURE.md)
[![Models](https://img.shields.io/badge/HuggingFace-vidu--s3--avatar--mini--int4-yellow.svg)](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)
[![License](https://img.shields.io/badge/License-Vidu%20S3%20Community-green.svg)](LICENSE)

[English](README.md) | **简体中文**

</div>

---

## 项目解决什么问题？

传统的实时交互式视频数字人通常高度依赖云端多卡集群与流媒体传输，不仅部署成本高，还会引入网络往返延时与隐私顾虑。**LocAvatar** 将完整的「语音检测 → 语音识别 → 对话生成 → 语音合成 → 口型同步视频生成 → 超分输出」链路全部压缩到**单张本地消费级 GPU** 上：

- **100% 本地闭环与隐私安全**：Silero VAD 端点检测、SenseVoice-Small-INT8 语音识别、MOSS-TTS-Nano-100M 语音合成、Vidu S3 Avatar Mini INT4 视频生成及 NanoVSR 2×/4× 超分全部在本地运行。
- **超越实时的生成吞吐**：原生 C++20/CUDA 引擎在 RTX 5090 上以 `384×640` + `2× NanoVSR` 输出 **768×1280** 达到 **40.66 fps**（**1.69× 实时**）；在 RTX 4090 上以 `288×480` + `2× NanoVSR` 输出 **576×960** 达到 **24.39 fps**，突破 24 fps 实时线。
- **任意人像上传与自适应尺寸**：支持上传任意比例照片，按短边（`288×2` 至 `768`）等比缩放，并通过「镜像模糊」或「居中裁剪」自动对齐到 32 像素网格。
- **零门槛对话体验**：内置常用回复即可开箱即用，也可在页面中直接添加、测试并切换多个兼容 OpenAI Chat Completions 的大语言模型。

---

## Demo 演示

<p align="center">
  <a href="https://files.locraft.app/locavatar/demo-zh.mp4">
    <img src="docs/images/demo-zh.png" alt="播放 LocAvatar 中文演示" width="880" />
  </a>
</p>

[▶ 播放中文演示（22 秒）](https://files.locraft.app/locavatar/demo-zh.mp4)

---

## 性能表现

以下数据均基于 `vidu_generate --benchmark` 实测（5 秒驱动音频、24 fps 共 120 帧、seed 42）。完整复现步骤与细节请参阅 [docs/BENCHMARKS.md](docs/BENCHMARKS.md)。

### RTX 5090（`sm_120`，`384×640` → `768×1280` 2× NanoVSR）

| 优化配置 | 5 秒视频热推理耗时 | 吞吐率 | 加速比 |
| --- | ---: | ---: | ---: |
| 基线（BF16 投影缓存） | 6.99 s | 17.17 fps | 1.00× |
| **MXFP8 缓存 + SageAttention + 算子融合** | **2.95 s** | **40.66 fps** | **2.37×** |
| + `VIDU_FAST_CUDNN=1`（非确定性） | 2.85 s | 42.19 fps | 2.46× |

### RTX 5090 不同分辨率吞吐率

| 基础分辨率 | 纯生成 FPS（实时倍率） | 开启 2× NanoVSR | 输出分辨率 | 2× 实时倍率 |
| --- | ---: | ---: | --- | ---: |
| `384×640` | — | **40.66 fps** | `768×1280` | **1.69×** |
| `480×800` | 33.09 fps (1.38×) | **26.99 fps** | `960×1600` | **1.12×** |
| `512×864` | 27.47 fps (1.14×) | 22.90 fps | `1024×1728` | 0.95× |
| `640×1056` | 17.66 fps (0.74×) | 14.67 fps | `1280×2112` | 0.61× |
| `768×1280` | 11.45 fps (0.48×) | 9.68 fps | `1536×2560` | 0.40× |

```mermaid
xychart-beta
    title "RTX 5090 各基础分辨率 + 2x 超分吞吐率 (FPS，24 FPS 为实时线)"
    x-axis ["384x640 (2x)", "480x800 (2x)", "512x864 (2x)", "640x1056 (2x)", "768x1280 (2x)"]
    y-axis "FPS" 0 --> 45
    bar [40.66, 26.99, 22.90, 14.67, 9.68]
```

### RTX 4090（`sm_89`，`288×480` → `576×960` 2× NanoVSR）

| 优化配置 | 5 秒视频热推理耗时 | 吞吐率 |
| --- | ---: | ---: |
| 优化前 | 5.69 s | 21.10 fps |
| BF16 投影缓存 + 算子融合 + Channels-Last VAE | **4.92 s** | **24.39 fps** |
| + `--sage-attention all` | **4.85 s** | **24.72 fps** |

### 权重体积、Blackwell NVFP4 与持久化权重缓存

| 权重格式 / 模式 | Backbone | Refiner | 合计体积 | 冷加载 → 热缓存加载 | 说明 |
| --- | ---: | ---: | ---: | :---: | :--- |
| 原始权重（`int4` + `int8`） | 16.00 GiB | 15.60 GiB | 31.60 GiB | ~31 s + ~29 s（无缓存） | 含 15.2 GiB 加载期即折叠丢弃的 AdaLN `modulate_proj` 权重 |
| **Packed + `--weight-cache`**（RTX 4090） | **6.90 GiB** | **9.60 GiB** | **16.50 GiB** | **`2.25 s` + `2.48 s`**（**提速 12–20×**） | 折叠 AdaLN + 预打包权重，输出像素完全一致（`PSNR = inf`） |
| **Blackwell NVFP4**（`sm_120`，cuBLAS 12.8+） | **7.46 GiB** | **5.17 GiB** | **12.63 GiB** | 自动直连加载预导出 `*_nvfp4.safetensors` | 体积缩小 60%，两套模型 + VAE + MOSS-TTS 可同时常驻单张 32 GB RTX 5090（E2M1/`SWIZZLE_32_4_4` 字节级 100% 校验通过，5090 原生 GEMM FPS 待上机实测） |

### RTX 2080 Ti（`sm_75`，`multigpu` 分支）

| 配置 | 基础 → 输出分辨率 | 测试时长 | 耗时明细 | 吞吐率 |
| --- | --- | --- | --- | ---: |
| **4× RTX 2080 Ti（`--pipeline`）** | `288×480` → `576×960` (2×) | 5 s (120 帧) | `pipeline_4gpu` **6.52 s** / 总热态 **7.42 s** | **16.17 fps** |
| **4× RTX 2080 Ti（`--no-pipeline`）** | `288×480` → `576×960` (2×) | 5 s (120 帧) | 总热态 25.56 s | 4.69 fps |
| **单卡 RTX 2080 Ti（离线最大尺寸）** | `384×640` → `768×1280` (2×) | 1 s (24 帧) | Backbone 2.73 s / Refiner 323.74 s | 非实时 |

### 语音链路性能（RTX 5090）

- **ASR（`SenseVoice-Small-INT8`，ONNX CPU 4 线程）**：4.8 秒音频单次完整识别仅 **71.4 ms**（约 **67× 实时**，支持中/英及标点 ITN）。
- **TTS（`MOSS-TTS-Nano-100M`，ONNX CUDA EP）**：约 **4.5× 实时**（短句 2.24 s 耗时 0.50 s；长句 6.96 s 耗时 1.58 s；原生输出 48 kHz 立体声）。

---

## 平台支持

| 平台 | 推理后端 | 当前状态 |
| --- | --- | --- |
| **Linux** | NVIDIA CUDA（`sm_75` / `sm_89` / `sm_120`） | **已支持**（纯 CLI、Web 语音 Demo 与多卡） |
| **Windows** | NVIDIA CUDA / AMD | *Coming Soon* |
| **macOS** | Apple Silicon (MLX) | *Coming Soon* |

### 待办事项

- [x] 多 GPU 支持（`--pipeline` 2 卡 / 4 卡并发流水线 + `2/3/4/8` 卡层切分；4× RTX 2080 Ti 已实测，2 卡及 3090/4090/5090 代码就绪待实测）
- [x] Blackwell NVFP4（`E2M1` + `1×16` UE4M3 `SWIZZLE_32_4_4`）后端与预导出权重（合计 `12.63 GiB`）+ 持久化权重缓存（`--weight-cache`）
- [x] **SenseNova-Realita-V1.0（H3）**原生 CUDA 引擎（`engines/nvidia/h3`）：支持 RefA2VA / RefA2V、NVFP4 ConvRot-256 + Pi-H3 1.5 DWD 离线折叠、17 帧因果 KV-Cache 流式推理（`h3_stream_daemon`）、FAST8 VAE 及 Web 实时 Demo 接入（`apps/web/run-h3-demo.sh`）。详见 [docs/H3_REALITA.md](docs/H3_REALITA.md)。
- [ ] Windows 桌面应用
- [ ] macOS 桌面应用

---

## 如何开始

### 1. 下载模型

从 Hugging Face（[`locraftapp/vidu-s3-avatar-mini-int4`](https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4)）下载统一模型包，内含 Vidu S3 Avatar Mini 主模型、Blackwell 预导出 NVFP4 权重（`diffusion_models/*_nvfp4.safetensors`，合计 `12.63 GiB`）以及 `tts/`、`asr/`、`vad/` 目录：

```bash
hf download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4

# 可选：非 Blackwell 显卡（RTX 4090 / 3090 / 2080 Ti）可跳过 12.63 GiB 的 NVFP4 权重以节省下载空间
hf download locraftapp/vidu-s3-avatar-mini-int4 --local-dir models/avatar-mini-int4 \
  --exclude "diffusion_models/*_nvfp4.*"
```

---

### 2. 纯 CLI 运行时：编译与运行

#### 环境依赖（Ubuntu / Linux）
- CUDA Toolkit（RTX 4090 需 `12.1+`，RTX 5090 需 `12.8+`）
- CMake `3.25+`、支持 C++20 的编译器、Rust & Cargo、`build-essential`、`libssl-dev`、`ffmpeg` / `ffprobe`
- Python `3.10+` 与对应 CUDA 版本的 PyTorch `2.8.0`（用于提供 LibTorch 与 cuDNN 库）

#### 编译构建

```bash
cuda_arch=120 # RTX 4090 请改为 89
cuda_root=/usr/local/cuda-12.8
build="$PWD/build-sm$cuda_arch"
models="$PWD/models/avatar-mini-int4"

python3 -m venv .venv
.venv/bin/python -m pip install 'torch==2.8.0' --index-url https://download.pytorch.org/whl/cu128

torch_root=$(.venv/bin/python -c 'import torch; from pathlib import Path; print(Path(torch.__file__).parent)')
cudnn_root="$torch_root/../nvidia/cudnn"

cmake -S . -B "$build" -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER="$cuda_root/bin/nvcc" -DCUDAToolkit_ROOT="$cuda_root" \
  -DCMAKE_CUDA_ARCHITECTURES="$cuda_arch" \
  -DLOCAVATAR_LIBTORCH_ROOT="$torch_root" -DLOCAVATAR_CUDNN_ROOT="$cudnn_root"
cmake --build "$build" -j 4
```

#### 运行生成 5 秒测试视频

```bash
nv="$torch_root/../nvidia"
export LD_LIBRARY_PATH="$nv/cudnn/lib:$nv/cuda_nvrtc/lib:$nv/nvjitlink/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=12 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 检查模型完整性
"$build/bin/vidu_validate" "$models" inspect

# RTX 5090 生成 5 秒 768x1280（384x640 + 2x 超分）视频（MXFP8）
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
  --cache-backbone-mxfp8 --cache-refiner-mxfp8 --cache-text-bf16 --sage-attention all \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output output.mp4

# 可选：RTX 5090 Blackwell 原生 NVFP4 模式（CUDA 12.8+，自动直连加载预导出的 *_nvfp4.safetensors）
"$build/bin/vidu_generate" \
  --model-root "$models" --avatar-size 384 640 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --duration 5 --exact-duration --seed 42 --cpu-threads 12 --benchmark \
  --cache-backbone-nvfp4 --cache-refiner-nvfp4 --sage-attention all \
  --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 \
  --output output-nvfp4.mp4
```

> - **RTX 4090（`sm_89`）**：将 `--cache-backbone-mxfp8 --cache-refiner-mxfp8` 替换为 `--cache-backbone-bf16`，基础尺寸使用 `--avatar-size 288 480`。
> - **秒级热加载（`--weight-cache`）**：追加 `--weight-cache /path/to/fast-ssd`（或设置环境变量 `LOCAVATAR_WEIGHT_CACHE`），将折叠后的 AdaLN 与预打包权重缓存到本地 SSD，可把 Backbone + Refiner 加载耗时从 ~60 s 降至 ~4.7 s（输出像素 `PSNR = inf` 完全一致）。
> - **手动导出 NVFP4 与自检**：运行 `"$build/bin/vidu_validate" "$models" export-nvfp4 "$out_dir"` 可从 `avatar-mini-int4` 自行导出 NVFP4 safetensors；运行 `"$build/bin/vidu_validate" --probe` 或 `--nvfp4-selftest` 可查看显卡支持情况与量化精度自检。

#### 多卡与单卡 RTX 2080 Ti 运行示例（`multigpu` 分支）

- **2 卡并发流水线（2 卡机器直接 `--pipeline`，或设置 `LOCAVATAR_PIPELINE_GPUS=2`）**：GPU `0` 常驻 Backbone，GPU `1` 常驻 Refiner + VAE + NanoVSR 重叠流水执行，适合双 RTX 3090 / 4090 / 5090，彻底消除每轮对话的 CPU↔GPU 权重切换。
- **4× RTX 2080 Ti（`--pipeline` 4 卡并发流水线）**：当可见卡数 `>= 4` 且单卡显存 `< 20 GiB` 时自动启用（GPU `0,1` 跑 Backbone，GPU `2,3` 跑 Refiner + VAE/NanoVSR）；在 4× 3090/4090/5090（`>= 24 GB`）上需显式传入 `--pipeline`：
  ```bash
  "$build/bin/vidu_generate" --model-root "$models" --avatar-size 288 480 \
    --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
    --prompt-file assets/demo/avatar_example_prompt.json --duration 5 --exact-duration \
    --fast-math --pipeline --seed 42 --benchmark \
    --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 --output output.mp4
  ```
- **2 / 3 / 4 / 8 卡（层切分串行模式）**：传入 `--no-pipeline` 并显式设置 `LOCAVATAR_BACKBONE_DEVICES` 与 `LOCAVATAR_REFINER_DEVICES`（例如 `0,1` 或 `0,1,2,3,4,5,6,7`；`>= 24 GB` 显卡默认只用 GPU `0`，必须通过环境变量指定）。8 卡机器开 `--pipeline` 仅使用 GPU `0..3`，可用 `CUDA_VISIBLE_DEVICES=4,5,6,7` 起第二个实例做并发。
- **单卡 RTX 2080 Ti（11 GB 离线）**：通过统一内存（`CudaWeightSet`）自动换页 16.7 GB INT8 Refiner，最高可跑 **`384×640` + 2× NanoVSR（输出 `768×1280`）**：
  ```bash
  CUDA_VISIBLE_DEVICES=0 "$build/bin/vidu_generate" --model-root "$models" --avatar-size 384 640 \
    --image assets/demo/avatar_example_image.png --audio assets/demo/avatar_example_audio.wav \
    --prompt-file assets/demo/avatar_example_prompt.json --duration 1 --exact-duration \
    --fast-math --no-pipeline --seed 42 \
    --nanovsr "$models/upscale_models/nanovsr_644k_x4.safetensors" --upscale 2 --output output-1gpu.mp4
  ```

完整多卡说明与各卡数配置矩阵请参阅 [docs/LINUX_NVIDIA.md](docs/LINUX_NVIDIA.md#multi-gpu-configuration-multigpu-branch)。

---

### 3. Web Demo：环境准备与运行

#### 安装前后端依赖

```bash
# 安装 Python 语音桥接依赖（务必安装 onnxruntime-gpu，避免与 CPU 版冲突）
.venv/bin/python -m pip install -r apps/web/server/vidu_live_requirements.txt

# 构建 React 前端（Node.js 22+）
(cd apps/web && npm ci && npm run build)
```

#### 启动服务

使用 [apps/web/run-demo.sh](apps/web/run-demo.sh) 启动（脚本会自动将 venv 下所有 `nvidia/*/lib` 加入 `LD_LIBRARY_PATH`，确保 `onnxruntime-gpu` 能加载 `libcufft.so.11` 走 CUDA 推理）：

```bash
ENGINE="$build/bin/vidu_generate" MODELS="$models" VENV="$PWD/.venv" \
  apps/web/run-demo.sh --host 0.0.0.0 --port 8894
# 可选：追加 --weight-cache /path/to/fast-ssd 启用本地权重缓存，或 --size 288x2|384x2|480x2 指定初始分辨率
```

- **自动显卡档位适配**：`vidu_live.py` 启动时自动调用 `vidu_validate --probe`，在 `>= 28 GiB` Blackwell 上选用 MXFP8 + `480x2`，在 `>= 20 GiB` Ada/Ampere（如 RTX 4090/3090）上选用 BF16 Backbone 缓存 + `288x2`，在 Turing/小显存卡上选用 `--fast-math` + `288x2`。

- **本机访问**：打开 `http://localhost:8894`
- **远程 HTTPS 反向代理**：追加 `--allowed-origin https://your-proxy.example.com:port`，前端会自动从 WebRTC 切换为 WebSocket 传输，解决代理下 UDP 不可用与麦克风权限问题。

#### 声音克隆（Web 界面 & 命令行）

在 Web 页面「对话音色」下拉框旁点击 **克隆声音**，可上传或录制 1–15 秒清晰单人语音（超过 15 秒自动裁剪前 15 秒），输入任意文本试听效果并命名保存，随即会出现在音色列表中并自动切换（无需重启视频推理进程）。

也可以通过命令行脚本 `apps/web/server/vidu_live_tts.py` 克隆并加载音色：

```bash
# 1. 克隆参考音频（超出 15 秒自动裁剪），保存音色 JSON 并合成试听 WAV
.venv/bin/python apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --clone reference.wav --name "我的声音" \
  --save-voice runs/web/voices/my-voice.json \
  --text "你好，这是我刚刚克隆的声音。" \
  --output cloned_test.wav

# 2. 命令行加载已保存的克隆音色 JSON 进行语音合成
.venv/bin/python apps/web/server/vidu_live_tts.py \
  --moss "$models/tts/moss-tts-nano-onnx" \
  --voice-file runs/web/voices/my-voice.json \
  --text "再次使用已保存的克隆音色。" \
  --output cloned_again.wav
```

保存到 `$WORK/voices/`（默认 `runs/web/voices/`）下的 `*.json` 音色文件会在启动 Web Demo 时自动加载到音色选择列表中。

---

## 优化细节

1. **MXFP8 投影缓存与 SageAttention（Blackwell / RTX 5090）**：为 Backbone 和 Refiner 启用 MXFP8 权重量化缓存（`--cache-backbone-mxfp8`、`--cache-refiner-mxfp8`），配合 `--sage-attention all` 与融合 CUDA Kernel，使 `384×640` + `2× NanoVSR` 从 `17.17 fps` 提升至 `40.66 fps`（**2.37×**）。
2. **Channels-Last LightVAE 与融合 H3 卷积**：消除 LightVAE 解码器内部的张量布局转置开销，并融合因果 H3 卷积。
3. **NanoVSR 整数倍 2× 权重折叠**：将 2× 下采样直接折叠进 ×4 NanoVSR 末尾的 Pixel-Shuffle 卷积权重中，并按条带分块（strip tiling）计算，大幅降低显存峰值。
4. **BF16 缓存适配（Ada / RTX 4090）**：通过 `--cache-backbone-bf16` + `--sage-attention all` 在 24 GB 显存内实现 `288×480` → `576×960` 的 24 fps 实时交付（`24.72 fps`）。
5. **Blackwell NVFP4（`E2M1` + `1×16` UE4M3 `SWIZZLE_32_4_4`）**：将 Backbone（`7.46 GiB`）与 Refiner（`5.17 GiB`）压缩至合计 `12.63 GiB`（相比 INT4+INT8 缩小 60%），预折叠 AdaLN 调制表并接入 Blackwell cuBLASLt 12.8+ 原生 `CUDA_R_4F_E2M1` GEMM（`--cache-backbone-nvfp4`、`--cache-refiner-nvfp4`），存在预导出 `diffusion_models/*_nvfp4.safetensors` 时自动直连加载。
6. **持久化权重缓存与 NanoVSR 冷启动加速**：`--weight-cache` 将预处理的权重持久化到本地 SSD（Backbone + Refiner 加载从 ~60 s 压缩至 ~4.7 s，输出比特级一致）；NanoVSR 默认采用 cuDNN `HEUR_MODE_A` 首选方案与单帧 `N=1` 特征提取，将首次编译耗时从 `24.1 s` 降至 `5.5 s` 且热态无回退。

---

## 实时流水线与已解决的关键问题

```mermaid
flowchart LR
    Browser[浏览器麦克风与界面] -->|WebRTC / WebSocket| Bridge[Python 媒体桥接服务]
    Bridge --> VAD[Silero VAD 0.4s 静音断句]
    VAD --> ASR[SenseVoice-Small-INT8]
    ASR --> LLM[内置回复 / 推测式 LLM]
    LLM --> TTS[MOSS-TTS-Nano CUDA]
    TTS -->|48kHz 立体声 WAV| Worker[vidu_generate --live-worker]
    Worker -->|0.5s RGB+PCM 流式窗口| Bridge
    Bridge -->|5 帧交叉淡入淡出| Browser
```

已解决的核心实时工程问题：

- **毫秒级抢话打断与协作式取消**：用户在数字人说话途中开口时，桥接服务通过 stdin 发送 `{"cancel": id}`，在下一个 0.5 秒窗口边界安全中止当前渲染，同时保证临时驱动音频 `drive.wav` 不被提前清理、stdin/stdout 协议不失步。
- **切换音色免重启引擎**：切换 TTS 音色时保持 `vidu_generate` 进程与待机动作循环常驻显存，仅重算开场白（约 17 秒恢复就绪），避免重复 CUDA/TRT 冷预热（110+ 秒）。
- **常用回复后台异步预热**：上传新形象或切换分辨率后，生成完待机循环和开场白即刻进入 `ready`；常用快捷回复与垫片台词在无活跃会话的空闲时间于后台逐条补齐。
- **ORT CUDA EP 动态库静默降级修复**：`run-demo.sh` 统一导出 venv 内所有 `nvidia/*/lib`，解决因缺少 `libcufft.so.11` 导致 MOSS TTS 静默回退到 CPU 慢速推理的问题。

---

## 参考项目

- **Vidu S3**：[shengshu-ai/Vidu-S3](https://github.com/shengshu-ai/Vidu-S3)
- **MOSS-TTS-Nano-100M**：[OpenMOSS-Team/MOSS-TTS-Nano-100M](https://huggingface.co/OpenMOSS-Team/MOSS-TTS-Nano-100M)
- **SenseVoice-Small**：[FunAudioLLM/SenseVoice](https://github.com/FunAudioLLM/SenseVoice)
- **Silero VAD**：[snakers4/silero-vad](https://github.com/snakers4/silero-vad)（MIT）
- **Wan2.2 VAE / LightVAE**：[Wan-AI/Wan2.2-TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B)（Apache-2.0）
- **T5Gemma**：[google/t5gemma-9b-9b-prefixlm-it](https://huggingface.co/google/t5gemma-9b-9b-prefixlm-it)
- **wav2vec2-base-960h**：[facebook/wav2vec2-base-960h](https://huggingface.co/facebook/wav2vec2-base-960h)（Apache-2.0）

---

## 开源协议

This product is based on Vidu S3.

LocAvatar 按 [Vidu S3 Community Model License Agreement](LICENSE) 发布，其中包含可接受使用政策。仓库内第三方代码和模型组件的适用条款及署名见[第三方声明](THIRD_PARTY_NOTICES.md)和 [NOTICE](NOTICE)。

---

## 社区交流

<p>
  <img src="assets/demo/locavatar%E4%BA%A4%E6%B5%81%E7%BE%A4.png" width="200" alt="扫码加入 LocAvatar 交流群" />
</p>
