# Windows 端到端联调计划

目标：从**双击安装包**到**屏幕上出现画面**，整条链路在 Windows 上可复现、可验收。

## 链路分解（6 个检查点）

| # | 检查点 | 通过标准 |
|---|---|---|
| C1 | 应用启动 | 进程起来，窗口出现，进入首启检测（不是白屏/闪退） |
| C2 | 启动自检 | 初始化 / 硬件 / 模型 三组结果正确显示，阻断项只有磁盘不足 |
| C3 | 模型供给 | 大文件命中本地缓存、小文件真实下载并通过 SHA-256、断点续传可用 |
| C4 | 后端就绪 | 无 `vidu_generate` 时进入音频模式（TTS/ASR 可用），有引擎时进视频模式 |
| C5 | 画面显示 | 视频区域能渲染并播放：真实引擎 → 实时帧；无引擎 → mock 视频源 |
| C6 | 打包复验 | 安装 NSIS/MSI 后重复 C1–C5，路径全部落在 `%APPDATA%\LocAvatar` |

## C3 的缓存策略（关键设计）

本地没有 39.66 GB 的完整权重，也没有必要每次都拉。按文件大小分两类：

| 类别 | 判定 | 行为 | 目的 |
|---|---|---|---|
| 大文件 | ≥ 8 MB | 命中本地缓存则跳过；未命中走真实下载（可中断、可续传） | 不阻塞联调 |
| 小文件 | < 8 MB | **每次强制重下**：删除本地副本后重新拉取 | 用真实网络反复验证下载/校验/改名链路 |

另提供 `seed_dir` 参数：把已有的模型目录（例如同事拷贝的 `avatar-mini-int4`）软链或复制进 `%APPDATA%\LocAvatar\models`，让 C4/C5 不必等 40 GB。

## 分步实现

### S1 启动与自检（C1、C2）
- 首启判定：`%APPDATA%\LocAvatar\config.json` 是否存在
- 自检三组：初始化（config/版本）、硬件（GPU/磁盘）、模型（manifest 命中情况）
- 引擎缺失不作为阻断项

### S2 模型供给（C3）
- 已完成：`models.rs`（manifest、状态、断点续传、SHA-256、`.partial` → 原子改名）
- 待做：按大小分流（大文件命中缓存 / 小文件强制重下）、`seed_dir` 导入
- 前端：启动卡片展示总进度、单组件进度、速度、剩余时间

### S3 后端就绪（C4）
- 已完成：`initialize()` 在引擎缺失时跳过 worker，继续加载 MOSS-TTS / SenseVoice
- 待验证：无模型时给出可读错误；有模型时 `phase=ready`

### S4 视频显示（C5）
- 有引擎：沿用现有 `--live-worker` 管线
- 无引擎：后端返回一段 **mock 帧序列**（由仓库内示例图生成，或直接播放 `docs/videos/demo-zh.mp4`），前端渲染路径与真实帧完全一致
- 验收：前端 Video 区域能播放、能切换尺寸预设、不报错

### S5 打包复验（C6）
- `npm run tauri build` → 安装 NSIS 版
- 验证安装目录 `%LOCALAPPDATA%\LocAvatar`、数据目录 `%APPDATA%\LocAvatar`
- 重复 C1–C5

## 风险与对策

| 风险 | 对策 |
|---|---|
| 无 NVIDIA 引擎（Windows） | C5 用 mock 源；真实引擎排入 Phase B（nvidia 移植） |
| 40 GB 下载耗时 | 缓存分流 + `seed_dir`；联调阶段只走小文件 |
| 校验失败 | 已实现自动重下一次，仍失败则报文件级错误 |
| MSI/NSIS 安装到不同目录 | 数据一律放 `%APPDATA%`，安装目录只读 |

## 验收命令

```powershell
# C3：只跑小文件，验证下载/校验/续传
cargo test --release models:: -- --nocapture

# C1/C2/C4：启动后读状态
curl http://127.0.0.1:8894/status

# C6：安装包产物
dir $env:LOCALAPPDATA\LocAvatar
dir $env:APPDATA\LocAvatar\models
```

## 进展（2026-12-13 首轮）

| 检查点 | 状态 | 证据 |
|---|---|---|
| C1 应用启动 | ✅ | `npx tauri build` 产物启动，窗口出现（`cargo build` 直编会加载 devUrl，必须走 Tauri CLI） |
| C2 启动自检 | ✅ | 首启卡片列出 3 个组件 / 42.58 GB，与 manifest 一致 |
| C3 模型供给 | ⚠️ 部分 | 小文件走 app 下载器并通过 SHA-256（cargo test 2/2）；大文件用 curl 预置（1.01 GB 语音栈落地） |
| C4 后端就绪 | ✅ | 无 `vidu_generate` 时 `/status` 返回 `phase=ready`，加载 10 个 MOSS 音色 |
| C5 视频显示 | ⚠️ 部分 | WS 持续推送二进制帧且校验和变化；画布显示的仍是静态 poster |
| C6 打包复验 | ⏳ 未做 | 需要 `npx tauri build` 出 NSIS/MSI 后安装复验 |

### 阻塞与结论

1. **HTTP/2 会挂死**：reqwest 默认协商 h2，经代理时连 `docs` 都会 0 字节卡住。
   改 `http1_only()` 后立刻恢复（实测 460–680 KB/s）。镜像 `hf-mirror.com` 反而更慢（70 KB/s）。
2. **CDN 会静默断流**：必须同时有「响应头 60s 超时」和「分块 30s 空闲超时」，两者都要能续传，否则进程永久挂起。
3. **旧 modelRoot 会污染启动**：`localStorage` 里残留 `E:\__test\LocAvatar\models\avatar-mini-int4`，
   导致后端去找不存在的 TTS 目录。启动前需要校验或清空。
4. **RDP 会话没有麦克风**：前端 `getUserMedia` 失败（`Requested device not found`），
   不会建立会话，所以画布停在 poster。要在无麦克风环境演示画面，需要一条「仅预览」通路。

## 进展（第二轮）

| 检查点 | 状态 | 证据 |
|---|---|---|
| C1 启动 | ✅ | 开发版与安装版都能起来 |
| C2 自检 | ⚠️ | 目前只有"模型"一项；初始化/硬件尚未在应用内呈现 |
| C3 模型供给 | ✅ | 大文件 curl 预置 + mock 开关；小文件走 app 下载器（SHA-256、续传、拒单重试） |
| C4 后端就绪 | ✅ | 安装版 `/status` → `phase=ready`，10 个音色 |
| C5 画面 | ✅ | 画布变化 34.74%；文字对话「你好啊」→「你说的是：你好啊」 |
| C6 打包 | ✅ | NSIS 10.99 MB / MSI 21.02 MB，装到 `%LOCALAPPDATA%\LocAvatar`，数据在 `%APPDATA%\LocAvatar` |

### 本轮修复

1. **安装包缺默认头像** → `assets/demo/avatar_example_image.png` 未随包分发，
   安装态报 `Read default portrait failed`。现作为 `resources/portrait.png`
   打包，`get_default_paths` 在源码路径不存在时回退到资源目录。
2. **安装位置被旧注册表劫持** → `HKCU\Software\locraft\LocAvatar` 默认值仍指向
   `E:\__test\LocAvatar`，新装也会落到旧路径。清掉该键后正常落到
   `%LOCALAPPDATA%\LocAvatar`。
3. **无麦克风无法开会话** → `getUserMedia` 失败不再阻断；WS 会话照常建立，
   画布由后端 mock 帧驱动。
4. **新增文字通道** → `{"type":"text"}` 复用回复链路（跳过 ASR），
   界面加输入框 + 发送按钮（回车也可）。

### 已知缺口

- 自检只有模型一项，缺「初始化 / 硬件」两组（C2 未闭合）。
- 文字回合只有文字回复，没有 TTS 语音。
- 真实视频引擎仍未在 Windows 上提供（Phase B）。

## 进展（第三轮 · 收尾）

自检补齐为三组，C2 闭合：

```
初始化   已配置
硬件     NVIDIA GeForce RTX 4090 · 24 GB · 50.42 GB 可用
模型     1 个组件 · 41.57 GB
```

- `PlatformInfo` 增加 `disk_free_bytes` / `disk_total_bytes`（Windows 走 `Get-PSDrive`，
  Unix 走 `df -k`），启动卡片据此判断磁盘是否够用。
- 安装版实测同样显示三组，说明资源与命令都随包生效。

### 六个检查点最终状态

| # | 检查点 | 证据 |
|---|---|---|
| ① | 应用启动 | 开发版 / 安装版均可启动并进入首启检测 |
| ② | 启动自检 | 初始化 / 硬件 / 模型 三组（见上图） |
| ③ | 模型供给 | `cargo test --release models::` 2/2；958.6 MB 缓存落地；mock 开关跳过大文件 |
| ④ | 后端就绪 | 无引擎 `/status` → `phase=ready`，10 个 MOSS 音色 |
| ⑤ | 画面 | 画布像素变化 34.74%；文字「你好啊」→「你说的是：你好啊」 |
| ⑥ | 打包 | NSIS 10.99 MB / MSI 21.02 MiB；装到 `%LOCALAPPDATA%\LocAvatar`，数据在 `%APPDATA%\LocAvatar` |

### 验收命令

```powershell
cargo test --release models:: -- --nocapture          # ③
curl http://127.0.0.1:8894/api/avatar-live/status     # ④
dir $env:LOCALAPPDATA\LocAvatar                       # ⑥
dir $env:APPDATA\LocAvatar\models                     # ⑥
```

## 进展（第四轮 · 文字对话的真实反馈）

打字回合原来只回文字，界面停在"等你开口"，看起来像没反应。现在：

```
ready → endpoint → transcript → reply_text → speaking → rendered → idle
```

- `speaking` 阶段合成 TTS 并推音频 + 视频帧；无引擎时帧来自合成源，
  有引擎时走 `render_stream`，前端渲染路径完全一致。
- mock 画面改成**铺满**：头像按输出分辨率 `resize_to_fill`，再叠加一条缓慢
  下移的亮带作为动作，不再是小贴图浮在渐变上。
- 客户端把协议事件折叠成 UI 阶段（`transcript→endpoint`、`reply_text→reacting`、
  `rendered→idle`），状态芯片不再显示原始事件名。
- 回车改为 `<form onSubmit>` + `onKeyDown`（带 `isComposing` 保护，避免中文输入法
  回车既上屏又发送）。

## 最终验收（第四轮）

安装版（NSIS 11.02 MB / MSI 21.08 MiB）完整复跑：

| # | 检查点 | 结果 |
|---|---|---|
| ① | 启动 | 安装版启动进入首启检测 |
| ② | 自检 | 初始化 / 硬件（RTX 4090 · 24 GB · 50.15 GB 可用）/ 模型 |
| ③ | 供给 | 语音栈 958.6 MB 落地；`cargo test --release models::` 2/2（含强制重下与 SHA-256） |
| ④ | 后端 | 无引擎 `phase=ready`，10 个音色 |
| ⑤ | 画面 | 头像铺满 + 缓慢亮带；文字回合 `speaking` 阶段推音频与帧 |
| ⑥ | 打包 | 装到 `%LOCALAPPDATA%\LocAvatar`，数据在 `%APPDATA%\LocAvatar` |

安装版实拍（文字回合，画面铺满）：

```
你    good morning
洛洛  你说的是：good morning
```

### 可复现命令

```powershell
cargo test --release models:: -- --nocapture        # ③ 下载/校验/续传
curl http://127.0.0.1:8894/api/avatar-live/status   # ④ phase=ready
dir $env:LOCALAPPDATA\LocAvatar                     # ⑥ 安装目录
dir $env:APPDATA\LocAvatar\models                   # ⑥ 数据目录
```

> 联调期需要 `LOCAVATAR_MOCK_BIG_CACHE=1` 跳过大文件（视频权重 41.57 GB），
> 真实引擎属 Phase B（nvidia 引擎 Windows 移植）。
