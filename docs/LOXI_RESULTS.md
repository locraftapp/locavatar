# Loxi-Edit · RTX 5090 · C++ 480p · Light 24-ch

[English](../README.md) · [简体中文](../README.zh-CN.md)

The two reels use the archived `native_480_ld.mp4` clips and corresponding `results.json` entries in report order. Both VAE stages use 24 channels. Timings belong to the recorded runs. The VRAM figure is the device memory in use at the end of inference. Playback is 24 FPS. Engine E2E includes skipped frames in the numerator and excludes external person detection and video packaging. The two sets use different inputs and runs, so their means cannot isolate the gain from FP8 optimization.

两组合集按报告顺序读取原生 480p 的 Light 24 通道编码与解码结果。视频按 24 FPS 播放，表中速度取自原始推理记录，显存为推理结束时的设备用量。引擎 E2E 按总帧数计算，包含门控跳过的帧，未计外部检测和视频封装耗时。两组输入及运行条件不同，均值之差不能用来衡量 FP8 优化收益。

Genjutsu cases 06, 08 and 11 have 116, 115 and 115 decodable frames respectively, versus 125 in the timing records. Each pair ends at the last shared frame. All 14 Genjutsu clips include audio; the official examples have no output audio.

Genjutsu 第 06、08、11 例的性能记录均为 125 帧，实际可解码帧数分别为 116、115、115。驱动与输出按共同可播放长度截取。全部 14 例 Genjutsu 输出均保留原视频音轨；官方案例的输出无音轨。

## loxi_genjutsu

[Higgsfield Genjutsu](https://higgsfield.ai/higgsfield-genjutsu-presets) · [English MP4](videos/loxi-genjutsu-en.mp4) · [中文 MP4](videos/loxi-genjutsu-zh.mp4)

| Case / 案例 | Size / 尺寸 | Frames / 收录帧 | Steady FPS / 稳态 | E2E FPS | VRAM / GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| 01_live_camera_flare | 480×832 | 125 | 20.94 | 20.05 | 12.18 |
| 02_live_formal_pose | 480×832 | 125 | 20.84 | 19.96 | 12.18 |
| 03_dance_floral_groove | 480×832 | 125 | 20.85 | 19.96 | 12.18 |
| 04_sing_snowy_rooftop | 480×832 | 125 | 20.83 | 19.94 | 12.18 |
| 05_fashion_walk | 480×832 | 125 | 20.76 | 19.88 | 12.18 |
| 06_fashion_glamour | 480×832 | 116 | 20.77 | 19.89 | 12.18 |
| 07_portrait_library | 480×832 | 125 | 20.83 | 19.95 | 12.18 |
| 08_live_portrait | 480×832 | 115 | 20.82 | 19.94 | 12.18 |
| 09_comedy_subway | 480×832 | 125 | 20.82 | 19.93 | 12.18 |
| 10_comedy_cashflow | 480×832 | 125 | 20.78 | 19.90 | 12.18 |
| 11_fashion_terrace | 480×832 | 115 | 20.81 | 19.92 | 12.18 |
| 12_portrait_sunset_floral | 832×480 | 125 | 20.82 | 19.94 | 12.18 |
| 13_sing_rap | 832×480 | 125 | 20.80 | 19.91 | 12.18 |
| 14_sing_subway | 480×832 | 125 | 20.78 | 19.90 | 12.18 |

## loxi_compare

[Loxi-Edit](https://soul-ailab.github.io/loxi-edit/#comparison) · [GitHub](https://github.com/Soul-AILab/Loxi-Edit/tree/main/assets) · [English MP4](videos/loxi-compare-en.mp4) · [中文 MP4](videos/loxi-compare-zh.mp4)

| Case / 案例 | Size / 尺寸 | Frames / 收录帧 | Steady FPS / 稳态 | E2E FPS | VRAM / GiB |
| --- | --- | ---: | ---: | ---: | ---: |
| official_dance | 480×832 | 125 | 20.02 | 19.22 | 11.80 |
| short-025 | 832×480 | 77 | 20.42 | 19.04 | 11.79 |
| short-029 | 832×480 | 73 | 20.47 | 19.01 | 11.79 |
| short-093 | 832×480 | 77 | 20.40 | 19.03 | 11.79 |
| short-094 | 832×480 | 77 | 20.41 | 19.04 | 11.79 |
| long-004 | 832×480 | 125 | 19.95 | 19.15 | 11.80 |
| long-029 | 832×480 | 125 | 19.96 | 19.16 | 11.80 |
| long-088 | 832×480 | 125 | 19.95 | 19.15 | 11.80 |
