# Commercial & Enterprise Licensing — LocAvatar

**Licensor:** VatarStudio LLC (`30 N Gould St Ste N, Sheridan, WY 82801, USA`)  
**Engine & Software License:** [Business Source License 1.1 (`BUSL-1.1`)](LICENSE) · Change Date: **4 years** from release (`2030-12-25` → Apache-2.0)  
**Licensing Contact:** [business@locraft.app](mailto:business@locraft.app)

---

## Do You Need a Commercial License?

This table applies to **LocAvatar's engine and application software** (`engines/*`, `apps/*`, `scripts/*`). Third-party pretrained model weights are licensed separately by their respective model authors (see [Model Weights vs. Engine Code](#model-weights-vs-engine-code)).

| Use Case | Free under `BUSL-1.1` | Commercial License Required |
| --- | :---: | :---: |
| Personal, hobbyist, or non-commercial projects | ✅ Free | — |
| Accredited academic or non-profit research & education | ✅ Free | — |
| Non-production evaluation, PoC, or benchmarking *(any company size)* | ✅ Free | — |
| Production use by individuals or companies with **Total Finances < USD $1,000,000** *(embedded as an internal component of your own end-user product, including on rented cloud GPUs)* | ✅ Free *(60-day grace period if you grow past $1M)* | — |
| Production use by organizations with **Total Finances >= USD $1,000,000** | — | 💼 **Required** |
| White-label or managed hosting on behalf of any `>= $1M` entity | — | 💼 **Required** |
| Standalone, general-purpose hosted model inference API or managed compute service competing with Locraft's hosted services *(any company size)* | — | 💼 **Required** |

> **Definition of Total Finances:** The highest of (i) trailing twelve-month (TTM) or most recent fiscal year gross revenue, (ii) total cumulative external funding raised (equity, convertibles, debt, grants), or (iii) annual operating budget — consolidated across You and all Affiliates (>50% ownership/control). See [`LICENSE`](LICENSE) for the full binding legal text.

---

## Model Weights vs. Engine Code

LocAvatar separates **inference engine software** (`BUSL-1.1`) from **third-party pretrained model weights** so you can choose models matching your jurisdiction and commercial requirements:

| Model / Engine Target | Engine Code License | Model Weight License | Worldwide Commercial Eligibility (incl. US/EU/UK/KR) |
| --- | --- | --- | --- |
| **Loxi-Edit** (`engines/nvidia/loxi-edit`, `engines/amd/loxi-edit`, `engines/swift-mlx`) | LocAvatar `BUSL-1.1` | **Apache-2.0** (Loxi-Edit, Wan2.1 VAE, LightVAE 24-ch) | ✅ **Yes** — no territorial restrictions |
| **WearAct-480p** (`engines/nvidia/wearact`, `engines/amd/wearact`, `engines/swift-mlx`) | LocAvatar `BUSL-1.1` | **Apache-2.0** (WearAct-480p, Wan2.2 VAE, LightVAE 64-ch) | ✅ **Yes** — no territorial restrictions |
| **SenseNova-Realita H3 / MiniMax-H3** (`engines/nvidia/h3`, `engines/amd/h3`, `engines/swift-mlx`) | LocAvatar `BUSL-1.1` | [MiniMax H3 Community License](licenses/MINIMAX-H3-LICENSE) | ⚠️ Excludes EU/UK/US/KR unless separately licensed by MiniMax |
| **Vidu S3 Avatar Mini** (`engines/nvidia/vidu-s3`, `engines/amd/vidu-s3`, `engines/swift-mlx`) | LocAvatar `BUSL-1.1` *(upstream Vidu S3 materials subject to `licenses/VIDU-S3-LICENSE`)* | [Vidu S3 Community License](licenses/VIDU-S3-LICENSE) | ⚠️ Excludes EU/UK/US/KR unless separately licensed by Shengshu |

Vendored open-source kernels under [`third_party/`](third_party/) (**FlashAttention-2** BSD-3-Clause, **SageAttention** Apache-2.0, **CUTLASS** BSD-3-Clause, **nlohmann/json** MIT) remain under their original permissive open-source licenses. See [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the complete list.

---

## Commercial Licensing Options

### 1. Growth & Enterprise Production License *(Embedded / Internal Production)*
For organizations (`>= $1M` Total Finances) running LocAvatar engines (`Loxi-Edit`, `WearAct-480p`, `H3`, `Vidu S3`, `NanoVSR`, or Desktop/Web runtimes) in production inside their own application, studio pipeline, or internal infrastructure.
- Commercial production rights across your organization and affiliates
- Right to maintain private internal forks and modifications
- Prebuilt optimized binaries across NVIDIA CUDA (`sm_80`–`sm_120`), AMD ROCm/HIP (`gfx1100`–`gfx1151`), and Apple Silicon Swift MLX
- Direct engineering support channel & priority bug fixes

### 2. Hosted API & Cloud Provider License *(Multi-Tenant / Inference Platforms)*
For inference API platforms, GPU clouds, and managed compute providers offering real-time avatar, virtual try-on, or character-swap generation as a commercial API or hosted service (excluded from the free grant under `LICENSE` Section 2(b)).
- Commercial right to expose LocAvatar engines behind customer-facing APIs or managed compute clusters
- Multi-GPU / cluster deployment and throughput tuning guidance
- Flexible licensing scaled to GPU fleet size or API volume

### 3. Custom Engine & Kernel Engineering *(Engine-as-a-Service)*
For studios, platforms, and AI labs that want native zero-Python C++20/CUDA, AMD ROCm/HIP, or Apple Silicon Swift MLX engines for proprietary checkpoints or custom video architectures.
- Dedicated bare-metal inference engine porting and custom quantization (NVFP4 / MXFP8 / FP8 / W4A8 / MLX INT4)
- Streaming VAE, attention, and real-time audio-video pipeline optimization
- Custom NDA / MSA and dedicated SLA

---

## FAQ

- **Can we evaluate LocAvatar in staging or run benchmarks before purchasing?**  
  Yes. Non-production evaluation and benchmarking are free for organizations of any size under `BUSL-1.1`.
- **I am an independent developer building a small paid product (< $1M) on rented cloud GPUs in the US using Loxi-Edit or WearAct-480p. Do I need a commercial license?**  
  No. Embedding LocAvatar's `Loxi-Edit` or `WearAct-480p` engine inside your own end-user application (not reselling a standalone hosted inference API) is permitted free of charge under `LICENSE` Section 1(c), and both Loxi-Edit and WearAct-480p weights are Apache-2.0 with no US territorial restrictions.
- **What happens if our product grows past $1M Total Finances?**  
  You have a built-in **60-calendar-day grace period** (`LICENSE` Section 3) to arrange a Commercial License without disrupting production.
- **Does a VatarStudio LLC Commercial License grant rights to Vidu S3 or MiniMax H3 weights?**  
  No. Commercial licenses from VatarStudio LLC cover LocAvatar's software and inference engines only. Pretrained weights remain governed by their respective model authors' licenses.
- **What happens on the Change Date (`2030-12-25`)?**  
  Each released version automatically converts to **Apache-2.0** four years after its first public distribution date. Newer versions continue under `BUSL-1.1` with their own 4-year Change Date.

---

## Contact

Email **[business@locraft.app](mailto:business@locraft.app)** to discuss commercial licensing, enterprise procurement (MSA / NDA / invoice), or custom engine engineering.

To help us respond quickly, please include:
1. **Company / project name & website**
2. **Use case** (embedded end-user product, hosted inference API, or custom engine/kernel work)
3. **Target engines & hardware** (e.g., Loxi-Edit / WearAct / H3 / S3, GPU models, and estimated scale)
4. **Target production timeline**
