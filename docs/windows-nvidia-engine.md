# Windows NVIDIA：构建、运行和验收 Vidu 引擎

这里验收的是原生 `vidu_generate`，不是 Tauri 启动页或安装包。使用仓库的示例人像和 WAV；不连接后端，不会在失败时用 mock 视频替代。使用本地模型即可，无需运行 Python 推理服务。

## 1. 准备环境

实测单卡为 RTX 4090 24 GB（WDDM），VS 2022 x64 Build Tools、Ninja、CMake 3.25+、CUDA 12.4、LibTorch 2.5.1+cu124、cuDNN 9、Rust/Cargo、FFmpeg 和 ffprobe。烟测脚本使用 Python 3 标准库。请让 FFmpeg 和 ffprobe 位于 PATH，FFmpeg 需要 libx264、AAC 和 drawtext。CUDA 编译工具链、LibTorch 和驱动需相互兼容；其他卡型不能套用本机实测结果。

在 **x64 Native Tools Command Prompt for VS 2022** 中切到仓库根目录。下例中的路径均按本机修改，环境变量只需在当前窗口设置。LibTorch 根目录应含 `include\ATen\ATen.h` 和 `lib\torch_cuda.dll`；cuDNN 根目录应含头文件和导入库。运行时优先使用 LibTorch 随附的整套匹配 DLL，避免混入不同版本的 cuDNN 子库。

```bat
set "TORCH_ROOT=D:\__dev\__tool\libtorch\libtorch"
set "CUDNN_ROOT=D:\__dev\__tool\cudnn"
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.4"
set "PATH=%TORCH_ROOT%\lib;%CUDA_PATH%\bin;%PATH%"
set "MODELS=%CD%\build-win\models"
cmake -S . -B build-win -G Ninja -DCMAKE_BUILD_TYPE=Release ^
  -DLOCAVATAR_BACKEND=nvidia -DCMAKE_CUDA_ARCHITECTURES=89 ^
  "-DCMAKE_CUDA_COMPILER=%CUDA_PATH%\bin\nvcc.exe" ^
  "-DLOCAVATAR_LIBTORCH_ROOT=%TORCH_ROOT%" "-DLOCAVATAR_CUDNN_ROOT=%CUDNN_ROOT%"
cmake --build build-win --target vidu_generate -j 6
build-win\bin\vidu_generate.exe --help
```

本次机器用 MSVC 14.44 搭配 CUDA 12.4，需在上面配置命令另加 `"-DCMAKE_CUDA_FLAGS=-allow-unsupported-compiler"`。这只是本次配置的记录；优先使用 CUDA 官方支持的编译器组合。`89` 是 4090 的编译目标，不是 5090 的目标。Rust tokenizer 通过 Cargo 锁文件构建，离线环境需已有依赖缓存。

**交付不能只复制 EXE**：`build-win\bin` 中的 `vidu_generate.exe`、`vidu_worker.dll`、`vidu-tokenizer.exe` 需要放在一起，并确保上面的运行库可解析。启动器先建立 CUDA 上下文，然后加载同目录的 worker DLL；MSVC 链接保留 torch_cuda 算子注册。用 `dumpbin /dependents build-win\bin\vidu_worker.dll` 确认 CUDA 版 LibTorch 依赖。`--help` 只能验证加载链路，不是推理验收。

## 2. 准备完整的模型目录

`%MODELS%` 应指向包含 `avatar-mini-int4.json` 的实际目录，而非其上级目录。相对组件路径由清单指定；示例为：

```text
avatar-mini-int4.json
diffusion_models/   # INT4 backbone、INT8 refiner 和配套配置
text_encoders/      # T5Gemma 与 tokenizer
audio_encoders/     # wav2vec
vae/                # Video VAE、LightVAE、DAC
```

保留各子目录结构和模型配置；不能把未下载完的 `.partial` 改名冒充权重。以下验证不需要语音识别、TTS 或 NanoVSR。模型根目录与可写的输出目录应分开。

## 3. 先验收长驻进程协议，再验收离线视频

```bat
python -B scripts\smoke-live-worker.py --engine build-win\bin\vidu_generate.exe ^
  --model-root "%MODELS%" --dll-dir "%TORCH_ROOT%\lib" ^
  --avatar-size 288 480 --duration 1 --timeout 600
```

同一进程先待机再说话。每轮 1 秒应有 2 块、24 帧不同的 RGB24 视频，48 kHz 双声道 s16le 音频；检查 `ready`、模型阶段、音频静音和非静音、两份 SHA-256 及正常退出。`--capture` 可指定一个新目录，保存每轮 `.rgb` 和 `.pcm`。若进行上限验证，把底图改成 `--avatar-size 288 512`，时长改为 `--duration 12`，每轮应收到 24 块、288 帧。采集原始两轮时约需 260 MB 额外磁盘。

```bat
build-win\bin\vidu_generate.exe --model-root "%MODELS%" ^
  --image assets\demo\avatar_example_image.png --audio assets\demo\avatar_example_audio.wav ^
  --prompt "She looks at the camera and speaks naturally." ^
  --avatar-size 288 480 --duration 1 --exact-duration --output build-win\example.mp4
ffprobe -v error -show_entries stream=codec_name,width,height,nb_frames,r_frame_rate,sample_rate,channels,duration -of compact build-win\example.mp4
```

更换输出文件名后才能重复运行。预期 H.264 288×480、24 帧、24 fps，AAC 48 kHz 双声道，音视频均 1 秒；同时有同名 JSON 报告。Windows 版在 drawtext 中显式选择系统 Arial 或 Segoe UI，避免无 fontconfig 时丢失 AI-generated 水印或封装崩溃。

## 4. 显存策略和本机实测

看 `ready.weight_strategy`，不要从磁盘权重大小推算显存：

- `managed`：仅在 CUDA 支持并发统一内存访问时走原有预取路径。
- `resident`：Windows 不支持并发统一内存时，默认压缩权重、短边 ≤288、长边 ≤512、不启用超分、条件编码后可用显存 ≥21 GiB 才尝试两阶段模型一起驻留；加载后若不足 4 GiB 空余则回退。加载时已把部分大矩阵归约为更小的运行时状态。这里没有使用 CUDA 托管页。
- `sequential`：分阶段加载，先释放 backbone 再载入 refiner。可在当前 cmd 临时 `set "LOCAVATAR_WDDM_SEQUENTIAL=1"` 强制复测，完成后 `set "LOCAVATAR_WDDM_SEQUENTIAL="` 恢复。此模式省显存，但每轮都要再次载入权重，不保证任意显卡和分辨率都能运行。

同机无超分，第二轮真实语音，单位为秒。冷启动单列，不包含在请求耗时内：

| 底图及语音时长 | 策略 | 启动至 ready | 首块 | 请求总耗时 |
| --- | --- | ---: | ---: | ---: |
| 288×480，1 s | sequential | 5.562 | 15.188 | 15.438 |
| 288×480，1 s | resident | 19.969 | 0.968 | 1.187 |
| 288×512，12 s | resident | 19.891 | 6.640 | 12.312 |
| 384×672，1 s | sequential（自动） | 5.531 | 15.484 | 15.890 |

两种 1 秒模式的待机、说话 RGB/PCM 四个文件逐字节相同。12 秒测试时 nvidia-smi 采样整卡峰值约 22,590 MiB。这里的 24 fps 是**媒体时间轴**；12 秒请求要先完成骨干网络再开始逐块交付，不能据此承诺低延迟直播。并发应用、模型、显卡以及驱动都会影响结果。

## 5. 桌面集成边界

当前开发树产物在 `build-win\bin`；桌面端 Windows 默认查找 `build\vidu_generate.exe`，且自动启动可能优先取默认路径。要集成时需一并配置上述三个产物、运行时 DLL、实际模型根目录与可写输出目录，并持续消费 worker 的 stderr。桌面初始化成功或播放 mock 不能代替上述检测。桌面自检、TTS/ASR、NanoVSR 超分、完整安装包和其他平台不在本次引擎验收范围。

## 6. 桌面文字 / 语音验收（不需要 LLM）

默认可选「文字」，启动该模式不会请求麦克风。选择「语音」才请求麦克风；未授权、没有设备或采集断开，可以回文字。两类输入经同一条回复、MOSS TTS 和原生视频链路。不配置 LLM 时，桌面端沿用 Web 的本地模板，例如「你好」→「你好，很高兴见到你。」，「谢谢」→「不客气。」。已适配问候、感谢、身份、能力和本机时间，不命中时会回复「你能多说一点吗？」，不会回显输入。本地文字不需要安装 SenseVoice 或 Silero，语音识别才需要它们；**语音输出仍需 MOSS TTS**。每次视频回复当前最长 12 秒。

Windows 开发树会优先查找 `build-win\bin` 的三件引擎产物。桌面使用的模型根路径可由当前启动进程的 `LOCAVATAR_MODEL_ROOT` 指定（默认 `%APPDATA%\LocAvatar\models`）；不复制、不覆盖现有模型。模型清单将 TTS 必需文件和 ASR/VAD 可选文件分开，因此缺少语音输入资产不会卡在首启下载。台词同时从 WebSocket 发 `reply_text`，引擎错误单独由 `turn_error` 报告；只有实际原生帧完成才会报告 `rendered.source=native`。没有视频引擎时可以发 `poster`，不算 CUDA 验收通过。

从仓库根目录可启动同一真实 Rust 服务做无头验收。需要上文的 PATH、已编译引擎、完整 TTS 及 CUDA 视频权重（ASR/VAD 可省）。如离线构建找不到 ORT，请把 `ORT_LIB_LOCATION` 指到现有 ONNX Runtime 的 `onnxruntime.lib` 所在目录，不要指到 CUDA 或模型目录。

```bat
set "LOCAVATAR_SMOKE_ENGINE=%CD%\build-win\bin\vidu_generate.exe"
set "LOCAVATAR_SMOKE_MODELS=%MODELS%"
set "LOCAVATAR_SMOKE_PORTRAIT=%CD%\assets\demo\avatar_example_image.png"
set "LOCAVATAR_SMOKE_WORK=%CD%\build-win\desktop-smoke"
set "LOCAVATAR_SMOKE_PORT=18915"
cargo test --manifest-path apps\desktop\src-tauri\Cargo.toml --locked --release --lib serve_real_desktop_backend -- --ignored --nocapture
```

等待窗口输出端口，连接 `ws://127.0.0.1:18915/api/avatar-live/native-ws`，发送 `{"type":"start","mode":"text","language":"zh"}`，收到 `ready.mode=text` 后发送 `{"type":"text","text":"你好"}`，全程不发麦克风二进制。检查原始输入、文字回复和媒体成功事件；原生媒体在 speaking/rendered 之间应有不同 RGB 帧、每帧 8000 字节的 48 kHz 双声道 PCM（至少一帧非静音）、总帧数与 rendered 一致。用完整模型根复测语音时选 `mode=voice`，传 16 kHz 单声道 s16le PCM 及末尾静音；应经过 VAD、SenseVoice 后进入同一回复链。终止测试服务后再启动下一实例，以免两个 worker 同时占满显存。
