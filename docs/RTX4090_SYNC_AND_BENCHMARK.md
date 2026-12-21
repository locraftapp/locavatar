# RTX 4090 (SM 89 / 24 GB) 同步部署、优化与全量评测复现指南

本指南用于将 `locavatar` (`main` / `h3` 分支) 上在 RTX 5090 完成的全部引擎优化、18 组官方用例 × 12 档尺寸全量评测套件，以及 `locavatar-char-01.jpg` 480×2 三引擎双语对话展示一键脚本同步到 **RTX 4090 (SM 89, 24 GB VRAM)** 机器并完整复现。

---

## 1. RTX 5090 (SM 120) vs RTX 4090 (SM 89) 优化对照

所有工程优化均已做好架构与显存自动适配（`h3_bundle.py` / `h3_live_worker.py` / `benchmarks/official/_bench_common.py`）：

| 优化项 | RTX 5090 (SM 120 / 32 GB) | RTX 4090 (SM 89 / 24 GB) |
| :--- | :--- | :--- |
| **Realita H3 DiT 权重** | `nvfp4-auto` 自动选 `SVDQuant-r32 NVFP4`（硬件 W4A4 FP4 TC） | `nvfp4-auto` 优先选 `nvfp4-base`（`ConvRot-256 NVFP4` W4A8 INT8 TC，无 LoRA 开销），若仅同步了 `SVDQuant-r32` 权重也可**原生无缝回退运行**（`sm89_svdquant_r32_h16_int8_tc` W4A8 INT8 TC + rank-32 BF16 旁路） |
| **3 级权重驻留 & 异步 DMA** | GPU 显存热缓存全驻留（0 pinned RAM 占用） | **新增 Tier-2 锁页主机内存（默认 12 GiB，`H3_DIT_PINNED_CACHE_MIB`）+ `linear_2slot` 独立拷贝流异步预取**：仅对溢出显存的权重提升至 pinned RAM，在 4090 风格显存溢出（4 GiB DiT cache）下实测 **`3.14 → 11.64 fps`（+3.65×）** |
| **Qwen3-VL-32B 文本编码器** | `qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors` (15.3 GB) | **完全通用！** 走 `h3_convrot_linear_nvfp4_int8_tc`（SM80+ INT8 TC），相比 INT8 省 ~10 GB 内存/磁盘且提速 ~44% |
| **Video VAE（FAST8 / Sol-24L / Full 36L）** | FP8 E4M3 cuBLASLt + SageAttention INT8 + 低优先级异步双流 + 零分配 `FlashScratch` + 8-warp 无屏障全局注意力 + GPU FidelityFX CAS（FAST8 `0.42` / **Sol-24L `0.25`** / 36L `0.28`） | **100% 全量生效！**（Ada SM 89 原生支持 FP8 E4M3 TC 与 INT8 SageAttention；通过 `--vae sol24` 可启用 24 层非因果 Sol-H3-VAE，与官方 PyTorch `NonCausalViTDecoder` 逐像素对齐 **64.19 dB PSNR**） |
| **实时防闪烁 & Prompt 硬化** | `vae_stream_blend_rgb24_kernel` 尾帧 `f+6` 修复 + `pingpong_loop` + RefA2V 抗字幕/防遮挡 Prompt + `seed=43` | **100% 全量生效！** |
| **原版 H3 + Pi-H3 1.5 2-step DWD** | `minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors`（0-VAE Sol DWD） | **100% 全量生效！**（走 SM89 INT8 Tensor Core W4A8 + 24 GB 自动显存配额） |
| **Vidu S3 权重缓存策略** | `--cache-backbone-mxfp8 --cache-refiner-mxfp8 --cache-text-bf16 --sage-attention all` | `run_s3_batch.py` 自动去掉 ~19 GB `--cache-refiner-bf16` 与 ~17 GB `--cache-text-bf16`（改用 packed INT8 Refiner），启用 `expandable_segments:True` 并按尺寸分批（`<=384` 用 `--cache-backbone-bf16 --sage-attention all`，`>=480` 切至 packed INT4 Backbone `--sage-attention all`，22–24 GB 全尺寸零 OOM） |
| **24 GB 显存配额 & OOM 回退** | 32 GB 预算（`dit_cache=12288 / reserve=5632`） | 自动检测 NVML 总显存，24 GB 自动切至 `10240 / 6144`（544: `8192/7168`，640: `4096/8192`，768: `1024/10240`）并内置 OOM 自动降配重试 |

---

## 2. 拉取代码 & 编译 SM 89 (RTX 4090) 原生引擎

```bash
cd /path/to/locavatar
git fetch origin
git checkout main
git pull origin main
```

### 一键编译 Vidu S3 + H3 (`vidu_generate` / `h3_stream_daemon` / `h3_generate`)

CUDA 12.1 ~ 12.8 均可编译 SM 89（`engines/nvidia/h3/src/cuda/h3_nvfp4_gemm.cu` 已处理 `CUDART_VERSION < 12080` 兼容）：

```bash
# 按本机实际路径调整 CUDA / cuDNN / LibTorch（如使用 .venv 内置 nvidia wheel）
VENV_SITE=$(.venv/bin/python -c 'import site; print(site.getsitepackages()[0])')
CUDNN_LIB="$VENV_SITE/nvidia/cudnn/lib/libcudnn.so.9"
LIBTORCH_ROOT="$VENV_SITE/torch"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda}"

# 1) 编译 H3（h3_stream_daemon + h3_generate）
cmake -S . -B build-sm89-h3 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DLOCAVATAR_BUILD_VIDU_S3=OFF \
  -DLOCAVATAR_BUILD_H3=ON \
  -DLOCAVATAR_BUILD_TESTS=OFF \
  -DLOCAVATAR_CUDNN_INCLUDE=/usr/include \
  -DLOCAVATAR_CUDNN_LIBRARY="$CUDNN_LIB"
cmake --build build-sm89-h3 --target h3_stream_daemon h3_generate -j "$(nproc)"

# 2) 编译 Vidu S3（vidu_generate + vidu_validate）
cmake -S . -B build-sm89 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=89 \
  -DCMAKE_CUDA_COMPILER="$CUDA_ROOT/bin/nvcc" \
  -DCUDAToolkit_ROOT="$CUDA_ROOT" \
  -DLOCAVATAR_BUILD_VIDU_S3=ON \
  -DLOCAVATAR_BUILD_H3=OFF \
  -DLOCAVATAR_BUILD_TESTS=OFF \
  -DLOCAVATAR_LIBTORCH_ROOT="$LIBTORCH_ROOT" \
  -DLOCAVATAR_CUDNN_INCLUDE=/usr/include \
  -DLOCAVATAR_CUDNN_LIBRARY="$CUDNN_LIB"
cmake --build build-sm89 --target vidu_generate vidu_validate -j "$(nproc)"
```

> 所有评测脚本会通过 `benchmarks/official/_bench_common.py` 自动按本机 SM 架构优先发现 `build-sm89-h3/bin` 与 `build-sm89/bin`，无需手动修改路径。

---

## 3. 模型权重清单与离线量化/折叠命令

默认目录布局（均可通过环境变量 `LOCAVATAR_S3_MODELS` / `LOCAVATAR_H3_MODELS` / `LOCAVATAR_ORIG_H3_DIT` 或 CLI 参数覆盖）：

```text
../models/
├── avatar-mini-int4/                                     # Vidu S3 (locraftapp/vidu-s3-avatar-mini-int4)
├── h3-realtime/                                            # H3 Realtime (locraftapp/h3-realtime；旧目录 SenseNova-Realita-V1.0-Comfyui 自动兼容)
│   ├── diffusion_models/
│   │   ├── minimax_h3_sensenova_realita_v1_pruned_svdquant_nvfp4.safetensors  # [RTX 5090 推荐，SM89 原生回退]
│   │   ├── minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors   # [RTX 4090 必选]
│   │   └── minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors         # [原版 H3 + Pi-H3 1.5 2-step DWD，已内置]
│   ├── text_encoders/
│   │   ├── qwen3vl_32b_minimax_h3_int8_convrot.safetensors
│   │   └── qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors                   # [推荐，4090 原生支持]
│   ├── tokenizer/tokenizer.json
│   ├── vae/
│   │   ├── fast-8L/decoder.safetensors
│   │   ├── fast_h3_vae_noncausal_24l_bf16.safetensors                         # [可选，Sol-H3 24L 非因果 VAE，--vae sol24]
│   │   ├── minimax_h3_video_vae_fp16.safetensors
│   │   └── minimax_h3_audio_vae_fp32.safetensors
│   └── upscale_models/nanovsr_644k_x4.safetensors
└── MiniMax-H3/
    └── diffusion_models/
        └── minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors         # [原版 H3 + Pi 2-step DWD]
```

如果 RTX 4090 机器上只有原始 INT8 权重，用仓库自带脚本 2 分钟内即可本地离线生成 NVFP4 权重（不依赖外部 `safetensors` 包）：

```bash
PY=.venv/bin/python
H3_ROOT=../models/SenseNova-Realita-V1.0-Comfyui

# 1) 生成 Realita H3 NVFP4 ConvRot-256 DiT（~10.5 GB，RTX 4090 推荐主权重）
$PY engines/nvidia/h3/scripts/quantize_realita_nvfp4.py \
  --dit "$H3_ROOT/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_int8_convrot.safetensors" \
  --output "$H3_ROOT/diffusion_models/minimax_h3_sensenova_realita_v1_pruned_nvfp4_convrot.safetensors"

# 2) 生成 Qwen3-VL-32B 4-bit NVFP4 ConvRot-256 文本编码器（25.3 GB -> 15.3 GB，4090 原生支持）
$PY engines/nvidia/h3/scripts/quantize_qwen_nvfp4.py \
  --input "$H3_ROOT/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors" \
  --output "$H3_ROOT/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_convrot.safetensors"

# 3)（可选：对比原版 H3 + Pi 2-step DWD）离线折叠 Comfy-Org REF2VA INT8 + Pi-H3 1.5 2-step DWD Adapter -> NVFP4
$PY engines/nvidia/h3/scripts/quantize_realita_nvfp4.py \
  --dit ../models/MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors \
  --merge-adapter ../models/MiniMax-H3/loras/pi_h3_1_5_2step_dwd_adapter_int8_convrot.safetensors \
  --output ../models/MiniMax-H3/diffusion_models/minimax_h3_ref2va_pi15_2step_dwd_nvfp4_convrot.safetensors
```

> 注意：`quantize_realita_svdquant_nvfp4.py` 产出的 `*_svdquant_nvfp4.safetensors` 在 RTX 5090 (SM 120) 上走硬件 W4A4 FP4 TC；若 RTX 4090 上仅同步了该单一权重文件，引擎也已原生支持通过 `sm89_svdquant_r32_h16_int8_tc`（W4A8 INT8 TC + rank-32 BF16 旁路）直接运行。若同目录同时存在 `nvfp4-base` 与 `nvfp4-svdquant`，`--h3-variant nvfp4-auto` 在 SM 89 上仍会优先选无 rank-32 开销的 `nvfp4-base`。
>
> **可选下载 Sol-H3-VAE (24L 非因果解码器)**：来源 `Efficient-Large-Model/Sol-H3-VAE/sol_h3_vae.safetensors`（与 `Open-H3-Regenerate-2K/vae_fast/fast_h3_vae_noncausal_24l.safetensors` 字节级一致），将大线性层转为 BF16 后保存为 `vae/fast_h3_vae_noncausal_24l_bf16.safetensors`（3.02 GiB，GPU FP8 缓存约 1.62 GiB），即可通过 `--vae sol24` 或 `--h3-vae sol24` 启用。

### 附：RTX 5090 实测 `FAST8 (8L) vs Sol-H3 (24L) vs Full 36L`（6 旗舰用例均值）

| 短边 | Video VAE 方案 | 5s 生成耗时 | FPS (稳态) | VAE 耗时 | 峰值显存 (均) | 清晰度 Lap / Ten |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **384** | FAST8 (8L, CAS 0.42) | 4.41s | 28.14 (28.68) | 0.71s | 23.54 GiB | 637.7 / 581 |
| **384** | **Sol-H3 (24L, CAS 0.25)** | **4.60s** | **26.95 (27.56)** | **1.31s** | 26.33 GiB | **747.5 / 689** |
| **384** | Full 36L (FP8+Sage, CAS 0.28) | 5.23s | 23.70 (24.16) | 2.89s | 24.67 GiB | 821.0 / 639 |
| **480** | FAST8 (8L, CAS 0.42) | 5.45s | 22.78 (23.47) | 1.21s | 24.59 GiB | 514.2 / 462 |
| **480** | **Sol-H3 (24L, CAS 0.25)** | **5.87s** | **21.14 (21.71)** | **2.28s** | 27.07 GiB | **629.3 / 569** |
| **480** | Full 36L (FP8+Sage, CAS 0.28) | 6.60s | 18.78 (19.22) | 4.47s | 24.90 GiB | 650.7 / 527 |
| **512** | FAST8 (8L, CAS 0.42) | 6.20s | 20.02 (20.56) | 1.75s | 25.37 GiB | 532.8 / 472 |
| **512** | **Sol-H3 (24L, CAS 0.25)** | **6.61s** | **18.77 (19.21)** | **2.63s** | 28.09 GiB | **650.3 / 578** |
| **512** | Full 36L (FP8+Sage, CAS 0.28) | 8.11s | 15.29 (15.57) | 6.31s | 25.93 GiB | 687.8 / 541 |

---

## 4. 一键复现全量评测（18 组官方用例 × 12 档尺寸 + 36L vs FAST8 A/B）

所有评测脚本已整理在 [`benchmarks/official/`](../benchmarks/official/) 目录中，输出默认落在 `../official_benchmark`（可用 `--benchmark-dir` 或 `LOCAVATAR_BENCHMARK_DIR` 指定）。

```bash
PY=.venv/bin/python
BENCH=../official_benchmark

# Step 1: 下载并准备全部 18 组官方统一输入（ref.png + 5s driving_5s.wav + 有效 official_5s.mp4 + s3_jobs.json + size_table.json）
# （已自动排除 09_refa2va / 01_refa2va 上游错配 MP4，并内嵌硬化 Prompt 与 vidu_s3_zh_group seed=43）
$PY benchmarks/official/prepare_official_inputs.py --benchmark-dir "$BENCH"

# [建议] 先用 2 个代表性用例 + 384/480 做快速冒烟验证（约 2 分钟）：
$PY benchmarks/official/run_h3_batch.py          --benchmark-dir "$BENCH" --cases 30_refa2v,vidu_s3_zh_group --sizes 384,480
$PY benchmarks/official/run_s3_batch.py          --benchmark-dir "$BENCH" --cases 30_refa2v,vidu_s3_zh_group --sizes 384,480 --resume
$PY benchmarks/official/run_orig_h3_dwd_batch.py --benchmark-dir "$BENCH" --cases 30_refa2v,vidu_s3_zh_group --sizes 384,480
$PY benchmarks/official/generate_report.py       --benchmark-dir "$BENCH"

# Step 2: 全量跑完 3 引擎 × 18 用例 × 12 档尺寸 = 648 条 5s 视频（全部支持断点续跑）
$PY benchmarks/official/run_s3_batch.py          --benchmark-dir "$BENCH" --resume
$PY benchmarks/official/run_h3_batch.py          --benchmark-dir "$BENCH"
$PY benchmarks/official/run_orig_h3_dwd_batch.py --benchmark-dir "$BENCH"

# Step 3: 跑 Realita H3 FAST8 (8L) vs Sol-H3 (24L) vs Full 36L 6 用例 × 384/480/512 单变量 A/B 对比（支持 --vaes sol24,full）
$PY benchmarks/official/run_realita_36l_vs_fast8.py --benchmark-dir "$BENCH" --vaes sol24,full

# Step 4: 生成统一交互式 HTML 评测报告（含同步播放、分引擎筛选、各阶段耗时与峰值显存明细）
$PY benchmarks/official/generate_report.py --benchmark-dir "$BENCH"
```

生成的报告文件：
- `$BENCH/report.html`：三引擎（Vidu S3 / Realita H3 FAST8 / 原版 H3 Pi2 DWD）18 × 12 = 648 条全量对比报告（标题自动显示 RTX 4090）。
- `$BENCH/realita_36l_vs_fast8.html`：6 组旗舰用例 × 384/480/512 的 Full 36L vs FAST8 + Vidu S3 清晰度/速度 A/B 报告。

---

## 4.5 一键跑 `locavatar-char-01.jpg` 480×2 三引擎双语对话对比（4090 / 5090 通用）

仓库已提供完全便携的一键脚本 [`benchmarks/official/run_char01_showcase.py`](../benchmarks/official/run_char01_showcase.py)（默认自带 [`assets/demo/locavatar-char-01.jpg`](../assets/demo/locavatar-char-01.jpg)），在 RTX 4090 上会自动：
- 自动发现 `build-sm89/bin/vidu_generate` 与 `build-sm89-h3/bin/{h3_stream_daemon,h3_generate}`；
- Vidu S3 自动走 `--sage-attention all`（packed INT4 Backbone ~5.5 GiB + packed INT8 Refiner ~9.5 GiB ≈ 15 GiB，在 22–24 GB 卡上免去 `--cache-backbone-bf16` 引起的 Unified Memory 换页抖动，实时吞吐较 BF16 缓存提升 **+40%–+100%**）；
- Realita H3 & 原版 H3 + Pi2 DWD 自动启用 24 GB 显存配额（`Sol-24L` 若存在则自动选用，也可用 `--h3-vae fast8` 跑更高帧率）+ OOM 自动降配重试；
- 自动合成离线双语语音（MOSS-TTS-Nano）、6 条完整 LocAvatar Web 界面视频（1200×780）、2 条 1080p 三引擎同屏对比视频（标注实测 GPU 型号 / FPS / 显存 + GitHub 徽标）及同步播放对比页 `index.html`。

```bash
# 默认 480×2 (480×640 -> 960×1280) 全套中/英三引擎对比（输出到 ../official_benchmark/char01_showcase_rtx4090 或指定目录）
.venv/bin/python benchmarks/official/run_char01_showcase.py \
  --out-dir ../official_benchmark/char01_showcase

# 可选参数：
#   --h3-vae fast8           # 强制 H3 使用 FAST8 VAE（4090 上更省显存、帧率更高）
#   --short-side 384         # 改跑 384×2 (384×512 -> 768×1024)
#   --langs zh               # 仅跑中文（更快）
#   --engines s3,realita_h3  # 仅跑指定引擎
#   --compose-only           # 仅重新合成视频与 HTML（复用已有片段）
```

完成后可通过 Web Demo 的 `/benchmark/char01_showcase/index.html` 直接在线同步播放对比。

---

## 4.6 RTX 4090（`sm_89` / 23,028 MiB）实测全量评测结果 & `--cache-backbone-bf16` 注意事项

> 测试环境：单卡 NVIDIA GeForce RTX 4090（`sm_89`，23,028 MiB / 22.49 GiB 可用显存，驱动 `560.35.03`，CUDA 12.1 + LibTorch 2.8.0 `cu126` / cuDNN 9.10），代码基线 `origin/h3`（`7b9f2c3` + `6e3e0d5`）。全量 **648/648 条** 三引擎矩阵 + **36/36 条** VAE A/B + **288×2 / 384×2** 双语 Showcase 全部 **零 OOM、零失败** 通过。

### 重要说明：24 GB 显卡上 Vidu S3 `--cache-backbone-bf16` / `--cache-refiner-bf16` 的取舍

| 运行模式 | 推荐参数（RTX 4090 / 24 GB） | 原因与实测差异 |
| :--- | :--- | :--- |
| **实时流式（`--live-worker` / Web Demo / Showcase）** | **`--sage-attention all`**（**不要传** `--cache-backbone-bf16` 与 `--cache-refiner-bf16`） | `--live-worker` 需在每轮对话中交替运行 Backbone 和 Refiner。开启 `--cache-backbone-bf16`（~14 GiB）叠加 packed INT8 Refiner（~9.5 GiB）> 23.5 GiB，会触发 CUDA Unified Memory 每轮来回换页，导致吞吐**腰斩**（`288×2` 从 **24.57 fps → 13.61 fps**，`384×2` 从 **15.63 fps → 8.88 fps**，TTFF 翻倍）。去掉 `--cache-backbone-bf16` 后，packed INT4 Backbone（~5.5 GiB）+ INT8 Refiner（~9.5 GiB）合计仅 ~15 GiB，两者几乎常驻 HBM（`xfer ≈ 0.07s`），直接提速 **+80%–+100%** 且全尺寸零 OOM。 |
| **批处理 / 离线 CLI（`--batch-daemon` / 单次 `vidu_generate`）** | `<=384`：`--cache-backbone-bf16 --sage-attention all`<br>`>=480`：**`--sage-attention all`** | 批处理/单次 CLI 按两阶段执行（先卸载 Backbone 再加载 Refiner），两者不同时占显存：`<=384` 时 14 GiB BF16 Backbone 可安全驻留，带来最高速度（`288×2` 均值 **24.29 fps**、`384` 均值 **16.61 fps**）；`>=480` 激活显存增大，必须去掉 `--cache-backbone-bf16` 切至 packed INT4 Backbone 才能在 22–24 GB 上无 OOM 跑通至 `768×1344`。 |
| **所有 24 GB 模式** | **禁止传 `--cache-refiner-bf16` 与 `--cache-text-bf16`** | Refiner BF16 缓存实测占 **~19 GiB**（超出 22–24 GB 预算，连 `384` 也会直接 OOM）；T5Gemma BF16 文本缓存占 **~17 GiB**。同时务必设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。 |

### A. 18 组官方用例 × 12 档尺寸全量三引擎矩阵（648 / 648 通过，5s 均值）

| 尺寸 | Vidu S3（216/216） | Realita H3 FAST8（216/216） | 原版 H3 + Pi-H3 2-step DWD（216/216） |
| :--- | :--- | :--- | :--- |
| **288** | **26.68 fps**（4.52s，17.1 GiB） | 稳态 **18.64 fps**（DiT 6.82s，19.1 GiB）\* | **24.54 fps**（5.07s，14.8 GiB） |
| **288+2x** | **24.29 fps**（4.96s，17.1 GiB） | 稳态 ~16.5 fps\*（18.1 GiB） | **21.20 fps**（5.67s，14.8 GiB） |
| **384** | **16.61 fps**（7.25s，17.9 GiB） | **12.23 fps**（稳态 12.49，10.19s，19.8 GiB） | **15.09 fps**（8.26s，17.0 GiB） |
| **384+2x** | **14.83 fps**（8.10s，17.9 GiB） | **10.70 fps**（11.26s，18.9 GiB） | **12.83 fps**（9.39s，17.0 GiB） |
| **480** | 10.38 fps（11.65s，14.2 GiB） | **11.29 fps**（稳态 11.67，11.00s，20.8 GiB） | 9.40 fps（13.35s，19.0 GiB） |
| **480+2x** | 9.03 fps（13.42s，15.7 GiB） | **9.36 fps**（12.85s，20.2 GiB） | 8.02 fps（15.11s，19.0 GiB） |
| **512** | 9.43 fps（12.78s，14.7 GiB） | **10.09 fps**（稳态 10.32，12.33s，21.5 GiB） | 8.09 fps（15.40s，18.9 GiB） |
| **512+2x** | 8.05 fps（14.98s，16.4 GiB） | **8.32 fps**（14.47s，20.9 GiB） | 6.92 fps（17.42s，18.9 GiB） |
| **544** | **8.18 fps**（14.75s，15.2 GiB） | 稳态 **8.86 fps**（DiT 14.01s，22.2 GiB）\* | 7.01 fps（17.85s，18.7 GiB） |
| **544+2x** | **7.01 fps**（17.23s，17.2 GiB） | 稳态 ~7.3 fps\*（19.8 GiB） | 5.98 fps（20.24s，18.7 GiB） |
| **640** | 5.69 fps（21.21s，15.3 GiB） | **6.03 fps**（稳态 6.26，20.64s，22.5 GiB） | 4.46 fps（28.34s，17.2 GiB） |
| **768** | 3.82 fps（31.58s，17.0 GiB） | **4.25 fps**（稳态 4.35，29.26s，22.4 GiB） | 3.04 fps（41.07s，18.3 GiB） |

*\*注：批处理中从 `544`（`dit_cache=8192`）切回下一用例 `288`（`dit_cache=10240`）会触发一次 ~20s 权重缓存重排，端到端 `gen_s` 计入了该开销，真实稳态推理速率以 `steady_chunk_fps` 为准。*

### B. RTX 4090 上 Realita H3 三档 Video VAE 单变量对比（6 旗舰用例 × 384/480/512，36 / 36 通过）

| 短边 | Video VAE 方案 | 稳态 FPS | DiT 耗时 | VAE 耗时 | 峰值显存（均值） | 清晰度（Lap / Ten） |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **384** | FAST8（8L，CAS 0.42） | **12.12 fps** | 9.94s | 1.80s | 19.91 GiB | — |
| **384** | **Sol-H3（24L 非因果，CAS 0.25）** | **10.39 fps** | 11.64s | **2.78s** | 21.98 GiB | **659.6 / 638** |
| **384** | Full 36L（FP8+Sage，CAS 0.28） | 9.72 fps | 12.65s | 5.64s | 22.13 GiB | 703.9 / 580 |
| **480** | FAST8（8L，CAS 0.42） | **11.51 fps** | 10.48s | 3.04s | 20.96 GiB | — |
| **480** | **Sol-H3（24L 非因果，CAS 0.25）** | **10.11 fps** | 11.87s | **4.35s** | 22.46 GiB | **676.8 / 606** |
| **480** | Full 36L（FP8+Sage，CAS 0.28） | 9.37 fps | 12.73s | 9.06s | 22.46 GiB | 733.7 / 571 |
| **512** | FAST8（8L，CAS 0.42） | **10.27 fps** | 11.77s | 5.37s | 21.62 GiB | — |
| **512** | **Sol-H3（24L 非因果，CAS 0.25）** | **9.01 fps** | 13.42s | **4.65s** | 22.42 GiB | **639.7 / 599** |
| **512** | Full 36L（FP8+Sage，CAS 0.28） | 8.06 fps | 14.96s | 11.63s | 21.05 GiB | 673.2 / 563 |

> RTX 4090 上 Sol-H3（24L）相比 Full 36L 的 VAE 解码提速 **2.03×–2.50×**，且 Tenengrad 边缘清晰度更高。

### C. RTX 4090 `locavatar-char-01` 实时双语三引擎对照（`288×2` & `384×2`）

| 档位（基础 → 输出） | 引擎 | 配置 | Showcase 实测 FPS（含落盘） | 纯流式无落盘 FPS | 首帧 TTFF | 峰值显存 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: |
| **288×2**<br>`288×384 → 576×768` | **Vidu S3** | INT4/INT8 紧凑常驻 + Sage + 2× NanoVSR | **18.69 fps** | **24.57 fps**（1.02× RT） | 4.96s（纯流式 2.6–3.1s） | 21.5 GiB |
| | **Realita H3** | ConvRot NVFP4 + Sol-24L + 2× SR | 12.82 fps（1× 稳态 **21.5 fps**） | — | **1.99s** | **20.0 GiB** |
| | **原版 H3 Pi2** | Ref2VA NVFP4 + Sol-24L + 2× NanoVSR | 5.55 fps | — | 28.32s（整段） | **18.1 GiB** |
| **384×2**<br>`384×512 → 768×1024` | **Vidu S3** | INT4/INT8 紧凑常驻 + Sage + 2× NanoVSR | **12.37 fps** | **15.63 fps** | 6.52s（纯流式 4.18s） | 22.5 GiB |
| | **Realita H3** | ConvRot NVFP4 + Sol-24L + 2× SR | 8.86 fps（1× 稳态 **16.8 fps**） | — | **2.34s** | 21.9 GiB |
| | **原版 H3 Pi2** | Ref2VA NVFP4 + Sol-24L + 2× NanoVSR | 4.66 fps | — | 30.50s（整段） | **17.8 GiB** |

---

## 5. 启动 8894 Web Demo（含实时 WebRTC + 评测报告静态浏览）

```bash
export LOCAVATAR_BENCHMARK_DIR="$(realpath ../official_benchmark)"
export H3_INT8_WEIGHT_CACHE=0
export LD_LIBRARY_PATH="$(.venv/bin/python -c 'import glob, site; print(":".join(sorted(glob.glob(site.getsitepackages()[0] + "/nvidia/*/lib"))))'):/usr/local/cuda/lib64:/usr/local/nvidia/lib:/usr/local/nvidia/lib64:/usr/lib/x86_64-linux-gnu"

.venv/bin/python apps/web/server/vidu_live.py \
  --engine build-sm89-h3/bin/h3_stream_daemon \
  --s3-engine build-sm89/bin/vidu_generate \
  --h3-engine build-sm89-h3/bin/h3_stream_daemon \
  --engine-type h3 \
  --models ../models/avatar-mini-int4 \
  --h3-models ../models/SenseNova-Realita-V1.0-Comfyui \
  --h3-variant nvfp4-auto \
  --image assets/demo/avatar_example_image.png \
  --work runs/web-live \
  --weight-cache runs/weight-cache \
  --size 384 \
  --host 0.0.0.0 \
  --port 8894
```

访问地址：
- 实时数字人 Demo：`http://<host>:8894/`
- 全量评测报告：`http://<host>:8894/benchmark/report.html`
- 36L vs FAST8 对比：`http://<host>:8894/benchmark/realita_36l_vs_fast8.html`

## Loxi-Edit

以下为 RTX 4090 复现步骤，尚未在该卡上实测换人。上文的数字人评测结果不适用于 Loxi-Edit。使用独立工作树保留现有分支，并在 4090 主机重新编译 SM89。需要 CUDA 12.8、cuDNN 9 开发文件、CMake 3.25+、Ninja 和 FFmpeg。

在 4090 的现有仓库中执行以下命令。安装 Hugging Face CLI 后，可下载 [`locraftapp/loxi-edit-fp8`](https://huggingface.co/locraftapp/loxi-edit-fp8) 中的四个权重文件，也可按[导出说明](../engines/nvidia/loxi-edit/README.md#export-from-the-upstream-weights)自行生成。

```bash
git fetch origin loxi-edit
git worktree add --detach ../locavatar-loxi-4090 FETCH_HEAD
cd ../locavatar-loxi-4090
git merge-base --is-ancestor b4b8996 HEAD && git merge-base --is-ancestor fe67f37 HEAD
git rev-parse HEAD
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
cmake -S engines/nvidia/loxi-edit/native -B build-loxi-sm89 -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-loxi-sm89 --target loxi_native -j4
```

前两次提交检查分别对应 FP8 优化与空镜门控。若检查失败，请先核对分支。使用同一段含空镜的 24 FPS 驱动视频和参考图，保持原生 480p、LightVAE 24 通道、帧数与预热次数一致。检测脚本需要 NumPy、PyTorch 和 torchvision，首次使用可能下载 SSDLite 权重。

```bash
set -eo pipefail
hf download locraftapp/loxi-edit-fp8 --local-dir models/Loxi-Edit-FP8 --exclude "demos/*"
export LOXI_FP8_DIR="$PWD/models/Loxi-Edit-FP8"
mkdir -p runs/loxi-4090
args=(--high "$LOXI_FP8_DIR/loxi_high_fp8_e4m3.safetensors"
      --low "$LOXI_FP8_DIR/loxi_low_fp8_e4m3.safetensors"
      --vae "$LOXI_FP8_DIR/lightvaew2_1_bf16.safetensors"
      --input-video driving.mp4 --ref-image target.png
      --width 480 --height 832 --max-frames 125 --warmup 1)
python engines/nvidia/loxi-edit/person_gate.py --input-video driving.mp4 \
  --width 480 --height 832 --max-frames 125 > runs/loxi-4090/gate.json
segments=$(python -c 'import json; print(json.load(open("runs/loxi-4090/gate.json"))["arg"])')
for mode in baseline gated; do
  extra=()
  if [[ $mode == gated ]]; then
    if [[ -z $segments ]]; then echo "未检测到可跳过区间，跳过门控对照"; continue; fi
    extra=(--active-segments "$segments")
  fi
  build-loxi-sm89/bin/loxi_native "${args[@]}" "${extra[@]}" \
    --out-mp4 "runs/loxi-4090/$mode.mp4" | tee "runs/loxi-4090/$mode.log"
done
```

检查片头空镜、人物入场、遮挡和重新出现时的画面，核对输出帧数及音画时长。保存每次日志中的 GPU 型号、`vae_dim`、`steady_fps`、`e2e_fps` 和 `vram_used_gib`。门控区间使用从零开始的帧号，包含两端，例如 `29:124`。检测耗时单独记录。
