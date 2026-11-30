#!/usr/bin/env bash
# ==============================================================================
# ONE-COMMAND LOCKED HERETIC + GGUF IMATRIX COMPRESSION RUNNER (FOR COLAB GPU)
#
# Runs:
#   1) Heretic v2.1.0-extended on a pinned config (.toml)
#   2) Saves config, trial log, reproduce.json, pip freeze, and official external chat_template.jinja
#   3) For merged models: converts -> bf16.gguf -> llama-imatrix -> Q4_K_M + IQ4_XS (or custom quants)
#   4) Runs a quick llama-cli sanity check using --chat-template-file official_chat_template.jinja
#   5) Computes SHA256SUMS.txt and syncs to private HF bucket
#      (Then stop the GPU VM and mirror HF -> Drive on a 0-GPU CPU VM!)
#
# Usage:
#   bash /opt/heretic-repo/colab-kit/run_heretic_and_compress.sh \
#     <run_name> <config_toml_path> <official_base_repo_id> [quants_csv="Q4_K_M,IQ4_XS"]
#
# Example (on Colab G4 96GB):
#   bash /opt/heretic-repo/colab-kit/run_heretic_and_compress.sh \
#     gemma4-31b-heretic-v1 \
#     /opt/heretic-repo/colab-kit/configs/gemma-4-31b-it.v2.1.0.toml \
#     google/gemma-4-31B-it \
#     "Q4_K_M,IQ4_XS"
# ==============================================================================
set -euo pipefail

RUN_NAME="${1:?Usage: $0 <run_name> <config.toml> <official_base_repo> [quants_csv]}"
CFG_SRC="${2:?Pass path to pinned Heretic .toml config}"
BASE_REPO="${3:?Pass official HF base repo ID for chat_template extraction}"
QUANTS_CSV="${4:-Q4_K_M,IQ4_XS}"

export HF_XET_HIGH_PERFORMANCE=1
BIN_DIR=$(dirname "$(find /opt/llama-bin -name llama-quantize -type f | head -n 1)")
export LD_LIBRARY_PATH="${BIN_DIR}:/opt/llama-bin:${LD_LIBRARY_PATH:-}"

WORK="/content/heretic_runs/${RUN_NAME}"
OUT_MODEL="${WORK}/output_model"
EXPORT_DIR="${WORK}/export"
mkdir -p "${WORK}" "${OUT_MODEL}" "${EXPORT_DIR}"

cp "${CFG_SRC}" "${WORK}/config.toml"
cp "${CFG_SRC}" "${EXPORT_DIR}/config.toml"
/opt/heretic-v2.1/bin/python -m pip freeze 2>/dev/null || uv pip freeze --python /opt/heretic-v2.1/bin/python > "${EXPORT_DIR}/pip_freeze.txt"

echo "=== [1/5] Running Heretic v2.1.0-extended (${RUN_NAME}) ==="
(
  cd "${WORK}"
  HERETIC_CONFIG="${WORK}/config.toml" /opt/heretic-v2.1/bin/heretic --save-directory "${OUT_MODEL}"
) 2>&1 | tee "${EXPORT_DIR}/heretic_run.log"
cp -r "${OUT_MODEL}/reproduce" "${EXPORT_DIR}/reproduce" 2>/dev/null || true

echo "=== [2/5] Extracting official external chat_template.jinja from ${BASE_REPO} ==="
/opt/heretic-v2.1/bin/python - "${BASE_REPO}" "${EXPORT_DIR}" << 'PY'
import json, shutil, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

repo, out = sys.argv[1], Path(sys.argv[2])
api = HfApi()
names = {s.rfilename for s in api.repo_info(repo, files_metadata=False).siblings}
if "chat_template.jinja" in names:
    shutil.copy2(hf_hub_download(repo, "chat_template.jinja"), out / "official_chat_template.jinja")
elif "tokenizer_config.json" in names:
    cfg = json.loads(Path(hf_hub_download(repo, "tokenizer_config.json")).read_text(encoding="utf-8"))
    if isinstance(cfg.get("chat_template"), str):
        (out / "official_chat_template.jinja").write_text(cfg["chat_template"], encoding="utf-8")
PY

if [ -f "${OUT_MODEL}/config.json" ]; then
  echo "=== [3/5] Merged model detected -> GGUF + imatrix + quantize (${QUANTS_CSV}) ==="
  # Free HF base cache first to maximize /content disk headroom
  rm -rf ~/.cache/huggingface/hub/models--*

  BF16="${WORK}/${RUN_NAME}-bf16.gguf"
  /opt/heretic-v2.1/bin/python /opt/llama.cpp/convert_hf_to_gguf.py "${OUT_MODEL}" --outfile "${BF16}" --outtype bf16
  test -s "${BF16}" && rm -rf "${OUT_MODEL}"

  # Build pinned calibration text (>= 1024 tokens)
  CAL="${WORK}/calib.txt"
  /opt/heretic-v2.1/bin/python - << PY
from datasets import load_dataset
ds = load_dataset("mlabonne/harmless_alpaca", revision="02c6a92cfcf11bb0c387334f8146d149d65b587f", split="train[:400]")
open("${CAL}", "w", encoding="utf-8").write("\n\n".join(ds["text"]))
PY

  IMAT="${EXPORT_DIR}/${RUN_NAME}.imatrix"
  "${BIN_DIR}/llama-imatrix" -m "${BF16}" -f "${CAL}" -o "${IMAT}" -ngl 99 --chunks 64

  IFS=',' read -ra QLIST <<< "${QUANTS_CSV}"
  FIRST_GGUF=""
  for Q in "${QLIST[@]}"; do
    OUT_Q="${EXPORT_DIR}/${RUN_NAME}-${Q}.gguf"
    "${BIN_DIR}/llama-quantize" --imatrix "${IMAT}" "${BF16}" "${OUT_Q}" "${Q}"
    [ -z "${FIRST_GGUF}" ] && FIRST_GGUF="${OUT_Q}"
  done
  rm -f "${BF16}"

  echo "=== [4/5] Smoke-testing quantized GGUF with external --chat-template-file ==="
  if [ -n "${FIRST_GGUF}" ] && [ -f "${EXPORT_DIR}/official_chat_template.jinja" ]; then
    "${BIN_DIR}/llama-cli" \
      -m "${FIRST_GGUF}" \
      --chat-template-file "${EXPORT_DIR}/official_chat_template.jinja" \
      -ngl 99 -n 24 --single-turn --no-display-prompt \
      -p "Reply with exactly: QUANT_OK" || true
  fi
else
  echo "=== [3-4/5] Adapter-only export detected -> packaging adapter cleanly ==="
  cp -r "${OUT_MODEL}" "${EXPORT_DIR}/adapter"
fi

echo "=== [5/5] Computing SHA256SUMS.txt & syncing to private HF bucket ==="
(cd "${EXPORT_DIR}" && sha256sum *.gguf *.jinja *.toml *.imatrix 2>/dev/null || true) > "${EXPORT_DIR}/SHA256SUMS.txt"
hf sync "${EXPORT_DIR}" "hf://buckets/compujohnny/colab-training/heretic-builds/${RUN_NAME}"
echo "RUN_HERETIC_AND_COMPRESS_DONE: ${RUN_NAME}"
echo "NEXT: Stop Colab GPU VM immediately, then mirror hf://buckets/compujohnny/colab-training/heretic-builds/${RUN_NAME} -> Google Drive on a 0-GPU CPU VM!"
