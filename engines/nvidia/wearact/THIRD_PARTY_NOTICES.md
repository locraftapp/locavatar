# Third-Party Notices

This directory (`engines/nvidia/wearact/`) implements LocAvatar's pure C++20/CUDA inference engine for **WearAct-480p**. LocAvatar's engine code in this directory is licensed under the root [Business Source License 1.1 (`BUSL-1.1`)](../../../LICENSE) (see also [COMMERCIAL.md](../../../COMMERCIAL.md)); it does **not** use Vidu S3 weights or Vidu S3 code. It integrates and optimizes components from the following upstream open-source projects:

1. **WearAct-480p** (`TaobaoTmall-AlgorithmProducts/WearAct`, `TaobaoTmall-AlgorithmProducts/WearAct-480p`)
   - Upstream repository: https://github.com/TaobaoTmall-AlgorithmProducts/WearAct
   - Model weights: https://huggingface.co/TaobaoTmall-AlgorithmProducts/WearAct-480p
   - Bundled components: `pipeline_wan.py` and `wan_src/` (TokenCat causal Wan2.2 wrapper).

2. **Wan2.2-TI2V-5B** (`Wan-AI/Wan2.2-TI2V-5B`)
   - Upstream model & architecture: https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B (Apache-2.0)

3. **LightVAE** (pruned 64-ch Wan2.2-TI2V-5B causal VAE decoder)
   - License: Apache-2.0
   - Used as an optional external drop-in decoder weight (`--lightvae`) without modifying encoder weights.
