# Heretic Locked Colab Kit (`compujohnny-v2.1-extended`)

Verified end-to-end on Colab GPU (`2026-11-30`).

## What Is Locked & Verified
- **Heretic v2.1.0** + upstream PR `#600` (2D MoE module activation fix) in `/opt/heretic-v2.1`
- **Heretic v1.4.0** fallback in `/opt/heretic-v1.4` (for 1.x recipes; never mix 1.x and 2.x configs!)
- **PyTorch `2.15.0+cu132`** + **`transformers` commit `8b6f2670278d`** (PR `#50919`, `Add DeepSeek-V4.1-Flash`)
- **`llama.cpp` `b12854` (`9fcc40d3d4c4`)** prebuilt Ubuntu CUDA 12.8 binaries (`3s` install) + `gguf-py` installed inside `/opt/heretic-v2.1` so `convert_hf_to_gguf.py` uses `transformers v5` (preventing the v4 `extra_special_tokens` crash)
- **5/5 target architectures verified**: `DeepSeek-V4.1-Flash-1017`, `Qwen3.8-27B`, `Qwen3.8-Flash-Next`, `GLM-5.3-Flash`, `Gemma-4-31B-it`
- **49/49 pytest + full GPU E2E verified**: Heretic → merge → `bf16.gguf` → `llama-imatrix` → `Q4_K_M` + `IQ4_XS` → `llama-cli --chat-template-file official_chat_template.jinja` → `SHA256SUMS.txt`

## One-Time Install on Any Fresh Colab GPU VM (~2 minutes)
```bash
git clone -b compujohnny-v2.1-extended https://github.com/compujohnny/heretic.git /opt/heretic-repo
bash /opt/heretic-repo/colab-kit/install_heretic_colab.sh
```

## Run Heretic + Compress to GGUF (`Q4_K_M`, `IQ4_XS`)
```bash
# Example: Gemma 4 31B on Colab G4 (96 GB VRAM)
bash /opt/heretic-repo/colab-kit/run_heretic_and_compress.sh \
  gemma4-31b-heretic-v1 \
  /opt/heretic-repo/colab-kit/configs/gemma-4-31b-it.v2.1.0.toml \
  google/gemma-4-31B-it \
  "Q4_K_M,IQ4_XS"
```
