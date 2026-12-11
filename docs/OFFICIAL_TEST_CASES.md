# 官方完整输入/输出测试用例清单（SenseNova-Realita H3 & Vidu-S3 Avatar）

本文档汇总了 **SenseNova-Realita-V1.0（H3）** 与 **Vidu-S3 Avatar（S3）** 来自官网及官方 GitHub 仓库的完整测试用例（参考图、音频、Prompt 与官方输出视频直链），方便在 RTX 4090 / RTX 5090 等机器上复现同一组基准与画质对照。

---

## 一、SenseNova-Realita-V1.0（H3）官方完整用例（共 8 个）

- **上游代码与输入**：`https://github.com/OpenSenseNova/SenseNova-Realita`
- **完整 Prompt 清单**：[`examples/examples.json`](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/examples.json)（共 30 组输入，其中下方 8 组同时具备官方完整输入 + 官方输出视频）
- **官网展示页**：`https://www.sensenova.ai/realita`
- **本地已缓存目录**（4090 机）：`/mnt/WujieAITeam/private/zgp/locraft/locavatar/realita-official-matrix/official_inputs/`

### 1. `RefA2V`（图片 + 驱动音频 → 严格对口型，数字人核心场景，2 个）

| ID | 原始画幅 | 输入音频 / 成片时长 | 输入参考图（GitHub Raw） | 输入驱动音频（GitHub Raw） | 官方输出视频（MP4） |
|---|---|---|---|---|---|
| `30_refa2v`<br>D069 英文竖屏 | `768×1344` | `174.5 s` / `174.5 s` | [reference.jpg](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/30_refa2v/reference.jpg) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/30_refa2v/audio.wav) | [d069-refa2v.mp4](https://www.sensenova.ai/realita/media/d069-refa2v.mp4) |
| `28_refa2v`<br>D058 英文竖屏 | `768×1344` | `174.5 s` / `174.5 s` | [reference.jpg](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/28_refa2v/reference.jpg) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/28_refa2v/audio.wav) | [d058-refa2v.mp4](https://www.sensenova.ai/realita/media/d058-refa2v.mp4) |

### 2. `RefA2VA`（图片 + 参考音色音频 → 同步生成视频与语音，6 个）

| ID | 原始画幅 | 参考音频 / 成片时长 | 输入参考图（GitHub Raw） | 输入参考音频（GitHub Raw） | 官方输出视频（MP4） |
|---|---|---|---|---|---|
| `09_refa2va`<br>中文女生切块控制 | `768×1344` | `3.0 s` / `22.2 s` | [reference.png](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/09_refa2va/reference.png) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/09_refa2va/audio.wav) | [README Demo MP4](https://github.com/user-attachments/assets/f6a005bf-3a7f-4735-90f0-41705f688acd) |
| `07_refa2va`<br>中文健身举哑铃 | `768×1344` | `3.0 s` / `20.1 s` | [reference.png](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/07_refa2va/reference.png) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/07_refa2va/audio.wav) | [r015-r005-dumbbell-color-refa2va.mp4](https://www.sensenova.ai/realita/media/r015-r005-dumbbell-color-refa2va.mp4) |
| `25_refa2va`<br>滑雪粉发女孩 | `768×1344` | `6.0 s` / `60.4 s` | [reference.jpg](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/25_refa2va/reference.jpg) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/25_refa2va/audio.wav) | [README Skiing MP4](https://github.com/user-attachments/assets/fe7ca8b0-630c-4b35-a5e8-439e61dbed33) |
| `10_refa2va`<br>2D 动漫中文角色 | `768×1344` | `3.0 s` / `14.4 s` | [reference.jpg](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/10_refa2va/reference.jpg) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/10_refa2va/audio.wav) | [README Illustrated MP4](https://github.com/user-attachments/assets/d0362eda-2d42-4474-a529-3ea1b1ab6366) |
| `01_refa2va`<br>波兰语横屏口播 | `1344×768` | `4.5 s` / `60.4 s` | [reference.jpg](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/01_refa2va/reference.jpg) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/01_refa2va/audio.wav) | [README Polish MP4](https://github.com/user-attachments/assets/57eeffad-1192-47eb-9905-982a87a3e137) |
| `05_refa2va`<br>哥伦布中文横屏 | `1344×768` | `3.0 s` / `20.1 s` | [reference.png](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/05_refa2va/reference.png) | [audio.wav](https://raw.githubusercontent.com/OpenSenseNova/SenseNova-Realita/main/examples/05_refa2va/audio.wav) | [r015-r005-columbus-refa2va.mp4](https://www.sensenova.ai/realita/media/r015-r005-columbus-refa2va.mp4) |

> **说明**：`OpenSenseNova/SenseNova-Realita` 的 `examples/` 下另外还有 `02_refa2v`、`27_refa2v`、`29_refa2v` 等仅有输入（图+音频+Prompt）但未公开对应官方输出 MP4 的样本；上面 8 组是官网和 README 中已公开完整输入+输出对照的全部样本。

---

## 二、Vidu-S3 Avatar（S3）官方测试用例

- **上游代码**：`https://github.com/shengshu-ai/Vidu-S3`
- **官网展示页**：
  - 国际站：`https://www.vidu.com/vidu-stream` · `https://www.vidu.com/vidu-stream/avatar`
  - 中文站：`https://www.vidu.cn/vidu-stream` · `https://www.vidu.cn/vidu-stream/avatar`
- **模型权重**：`https://huggingface.co/GensPI/Vidu-S3`（LocAvatar INT4 精简版：`https://huggingface.co/locraftapp/vidu-s3-avatar-mini-int4`）

### 1. 官方 GitHub 标准离线 Avatar 输入集（完整输入：首帧图 + 30s 驱动音频 + 10 段 Prompt 时间线）

上游 `shengshu-ai/Vidu-S3` 仓库内置了 1 组完整的 30 秒离线数字人测试输入（本仓库 [`assets/demo/`](../assets/demo/) 已同步镜像）：

| 组成部分 | 规格 | 上游 GitHub Raw 直链 | 本仓库本地路径 |
|---|---|---|---|
| 参考首帧图 | `941×1672` PNG（9:16 竖屏主播） | [avatar_example_image.png](https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/main/assets/avatar_example_image.png) | `assets/demo/avatar_example_image.png` |
| 驱动音频 | `30.0 s`, `24 kHz` 单声道 WAV | [avatar_example_audio.wav](https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/main/assets/avatar_example_audio.wav) | `assets/demo/avatar_example_audio.wav` |
| Prompt 时间线 | 10 段 × 3 s JSON（含动作/口型/场景约束） | [avatar_example_prompt.json](https://raw.githubusercontent.com/shengshu-ai/Vidu-S3/main/assets/avatar_example_prompt.json) | `assets/demo/avatar_example_prompt.json` |
| 说明 / 对照输出 | 上游仓库未直接提交官方离线 MP4，可通过官方 CLI `bash scripts/run_avatar.sh --variant pro` 生成；本仓库附带 S3-Mini 实机录制参考 | — | `docs/videos/demo-zh.mp4`、`docs/videos/demo-en.mp4` |

### 2. Vidu-S3 官网官方展示成片（共 9 个带原声官方输出 MP4 + 首帧海报，可抽帧/抽音作跨模型对齐基准）

`vidu.com/vidu-stream`（英文站）与 `vidu.cn/vidu-stream`（中文站）未单独提供 WAV 下载链接，但每个数字人展示案例均公开了**完整带原声的官方输出 MP4** 及 **首帧海报 WebP**。下载 MP4 后可直接抽取第 0 帧作为参考图、抽取音频轨作为驱动音频，从而在 **S3 与 H3** 上用完全相同的真实人像 + 语音输入与官方成片做 1:1 盲测对比：

#### A. 国际站英文数字人 Showcase（`https://www.vidu.com/vidu-stream`）

| ID | 分辨率 | 时长 | 音轨 | 首帧海报（WebP） | 官方输出视频（MP4） |
|---|---|---|---|---|---|
| `vidu_s3_en_wiki` | `1080×1920` | `56.6 s` | 有原声 | [poster.webp](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-wiki-poster-0e09731c.webp) | [s3-industry-companionship-en-wiki-4c12c0d9.mp4](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-wiki-4c12c0d9.mp4) |
| `vidu_s3_en_01` | `720×1280` | `15.0 s` | 有原声 | [poster.webp](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-01-poster-a871f175.webp) | [s3-industry-companionship-en-dec05-01-7413039d.mp4](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-01-7413039d.mp4) |
| `vidu_s3_en_02` | `720×1280` | `23.0 s` | 有原声 | [poster.webp](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-02-poster-53b05a31.webp) | [s3-industry-companionship-en-dec05-02-910e0fd5.mp4](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-02-910e0fd5.mp4) |
| `vidu_s3_en_03` | `720×1280` | `48.3 s` | 有原声 | [poster.webp](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-03-poster-9cf3416c.webp) | [s3-industry-companionship-en-dec05-03-91548c5f.mp4](https://image01.cf.vidu.studio/vidu/media-asset/s3-industry-companionship-en-dec05-03-91548c5f.mp4) |
| `vidu_s3_avatar_cap` | `720×960` | `10.0 s` | 有原声 | [poster.webp](https://image01.cf.vidu.studio/vidu/media-asset/vidu-s3-avatar-capability-v2-desktop-poster-a87f65a5.webp) | [vidu-s3-avatar-capability-v2-desktop-b9bcee7c.mp4](https://image01.cf.vidu.studio/vidu/media-asset/vidu-s3-avatar-capability-v2-desktop-b9bcee7c.mp4) |

#### B. 中文站中文数字人 Showcase（`https://www.vidu.cn/vidu-stream`）

| ID | 分辨率 | 时长 | 音轨 | 首帧海报（WebP） | 官方输出视频（MP4） |
|---|---|---|---|---|---|
| `vidu_s3_zh_03` | `1440×2560` | `16.0 s` | 48 kHz 立体声 | [poster.webp](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-03-poster-56916f2f.webp) | [s3-industry-companionship-zh-03-f13e6be7.mp4](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-03-f13e6be7.mp4) |
| `vidu_s3_zh_04` | `1080×1920` | `20.7 s` | 44.1 kHz 立体声 | [poster.webp](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-04-poster-4642f09c.webp) | [s3-industry-companionship-zh-04-c0fbeac7.mp4](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-04-c0fbeac7.mp4) |
| `vidu_s3_zh_interactive` | `1440×2560` | `16.0 s` | 48 kHz 立体声 | [poster.webp](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-interactive-01-poster-e87c5636.webp) | [s3-industry-interactive-01-66443f1a.mp4](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-interactive-01-66443f1a.mp4) |
| `vidu_s3_zh_group` | `1440×2560` | `57.9 s` | 44.1 kHz 立体声 | [poster.webp](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-group-poster-0ad42a5d.webp) | [s3-industry-companionship-zh-group-5097e142.mp4](https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-group-5097e142.mp4) |

> 注：官网另有两段无音轨能力展示（[offline-feature-9dd38e32.mp4](https://image01.cf.vidu.studio/vidu/media-asset/offline-feature-9dd38e32.mp4)、[props-feature-2746b842.mp4](https://image01.cf.vidu.studio/vidu/media-asset/props-feature-2746b842.mp4)），适合观察动作/道具交互，不用于音频驱动口型评测。

---

## 三、在 RTX 5090 / 4090 上一键准备与复现命令

### 1. 下载 4090/5090 共用 H3 精简模型包（43.39 GiB）

```bash
huggingface-cli download locraftapp/SenseNova-Realita-V1.0-Comfyui \
  --local-dir ./SenseNova-Realita-V1.0-Comfyui
```

### 2. 从任意官方 Vidu-S3 Showcase MP4 抽取“首帧图 + 驱动音频”

```bash
# 例：抽取 vidu_s3_zh_03 的首帧 PNG 和 32kHz 立体声 WAV
curl -sSL -o vidu_s3_zh_03.mp4 \
  https://image01-aliyun.vidu.zone/vidu/media-asset/s3-industry-companionship-zh-03-f13e6be7.mp4
ffmpeg -y -i vidu_s3_zh_03.mp4 -vframes 1 vidu_s3_zh_03_ref.png
ffmpeg -y -i vidu_s3_zh_03.mp4 -vn -ar 32000 -ac 2 -c:a pcm_s16le vidu_s3_zh_03_audio.wav
```

### 3. 运行 SenseNova-Realita（H3）原生 4-step Renoise 基准

```bash
# 以 30_refa2v 为例（384×640，90 帧 = 5 chunks）
python3 engines/nvidia/h3/scripts/h3_run.py \
  --models ./SenseNova-Realita-V1.0-Comfyui \
  --variant nvfp4-base \
  --image ./30_refa2v/reference.jpg \
  --driving-audio ./30_refa2v/audio.wav \
  --prompt "<来自 examples.json 的 global_text>" \
  --motion-prompt "<来自 examples.json 的 segments[0].prompt>" \
  --width 384 --height 640 --frames 90 \
  --steps 4 --schedule euler --sampler renoise --video-shift 5.0 \
  --attention-backend sage-int8 \
  --out ./out_30_refa2v_384x640
```

### 4. 用同一组输入跑 Vidu-S3（S3-Avatar Mini INT4）对照

```bash
# 使用 assets/demo/avatar_example_* 或上方任意抽取的 ref.png + audio.wav
./build/bin/vidu_avatar_cli \
  --model-dir ./vidu-s3-avatar-mini-int4 \
  --image assets/demo/avatar_example_image.png \
  --audio assets/demo/avatar_example_audio.wav \
  --prompt-file assets/demo/avatar_example_prompt.json \
  --output ./out_s3_avatar_example.mp4
```
