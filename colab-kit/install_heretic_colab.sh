#!/usr/bin/env bash
# ==============================================================================
# ONE-TIME LOCKED COLAB INSTALLER (Tested & Verified on Colab GPU 2026-11-30)
#
# Installs the exact verified, version-locked toolchain on any Colab GPU VM:
#   - /opt/heretic-v2.1  : compujohnny/heretic (v2.1.0 + PR #600)
#                          + torch 2.15.0+cu132
#                          + transformers @ 8b6f2670278d (PR #50919 DeepSeek-V4.1)
#                          + gguf-py from llama.cpp b12854 (transformers v5 GGUF export!)
#   - /opt/heretic-v1.4  : heretic v1.4.0 fallback env (for 1.x recipes)
#   - /opt/llama-bin     : prebuilt official llama.cpp b12854 Ubuntu CUDA 12.8 binaries
#   - /opt/llama.cpp     : llama.cpp source pinned at exact tag b12854 (9fcc40d3d4c4)
#
# Usage on any fresh Colab GPU VM:
#   git clone -b compujohnny-v2.1-extended https://github.com/compujohnny/heretic.git /opt/heretic-repo
#   bash /opt/heretic-repo/colab-kit/install_heretic_colab.sh
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

LLAMA_TAG="b12854"
LLAMA_COMMIT="9fcc40d3d4c42d8187e567243f840899985929e0"
TRANSFORMERS_GIT="git+https://github.com/huggingface/transformers.git@8b6f2670278d1d91628f958d730b1b7276737c4d"

echo "=== [1/5] Install uv ==="
command -v uv >/dev/null 2>&1 || (curl -LsSf https://astral.sh/uv/install.sh | sh)
export PATH="$HOME/.local/bin:$PATH"

echo "=== [2/5] Install pinned official llama.cpp ${LLAMA_TAG} Ubuntu CUDA 12.8 binaries (~3s) ==="
rm -rf /opt/llama-bin
mkdir -p /opt/llama-bin
curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/llama-bin.tar.gz
curl -fsSL "https://github.com/ggml-org/llama.cpp/releases/download/${LLAMA_TAG}/cudart-llama-${LLAMA_TAG}-bin-ubuntu-cuda-12.8-x64.tar.gz" -o /tmp/llama-cudart.tar.gz
tar -xzf /tmp/llama-bin.tar.gz -C /opt/llama-bin --strip-components=1 2>/dev/null || tar -xzf /tmp/llama-bin.tar.gz -C /opt/llama-bin
tar -xzf /tmp/llama-cudart.tar.gz -C /opt/llama-bin --strip-components=1 2>/dev/null || tar -xzf /tmp/llama-cudart.tar.gz -C /opt/llama-bin
rm -f /tmp/llama-bin.tar.gz /tmp/llama-cudart.tar.gz

if [ ! -d /opt/llama.cpp/.git ]; then
  git clone --depth 1 --branch "${LLAMA_TAG}" https://github.com/ggml-org/llama.cpp /opt/llama.cpp
fi
git -C /opt/llama.cpp checkout "${LLAMA_COMMIT}" 2>/dev/null || git -C /opt/llama.cpp checkout "tags/${LLAMA_TAG}"

echo "=== [3/5] Build locked /opt/heretic-v2.1 environment (Python 3.12 + cu128/cu132 + transformers#50919 + gguf-py) ==="
uv venv /opt/heretic-v2.1 --python 3.12 --clear
uv pip install --python /opt/heretic-v2.1/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  torch==2.15.0 torchvision==0.29.2
uv pip install --python /opt/heretic-v2.1/bin/python \
  -e "${REPO_DIR}" \
  -e /opt/llama.cpp/gguf-py \
  sentencepiece protobuf mistral-common pytest
uv pip install --python /opt/heretic-v2.1/bin/python --no-deps --force-reinstall "${TRANSFORMERS_GIT}"

echo "=== [4/5] Build locked /opt/heretic-v1.4 fallback environment (for 1.x recipes) ==="
rm -rf /opt/heretic-v1.4-src
git clone --depth 1 --branch v1.4.0 https://github.com/compujohnny/heretic.git /opt/heretic-v1.4-src
uv venv /opt/heretic-v1.4 --python 3.12 --clear
uv pip install --python /opt/heretic-v1.4/bin/python \
  --index-url https://download.pytorch.org/whl/cu128 \
  --extra-index-url https://pypi.org/simple \
  torch==2.15.0 torchvision==0.29.2
uv pip install --python /opt/heretic-v1.4/bin/python /opt/heretic-v1.4-src

echo "=== [5/5] Verify installation ==="
/opt/heretic-v2.1/bin/python -c '
import torch, transformers, gguf, heretic, importlib.metadata as m
print("heretic v2.1:", m.version("heretic-llm"), "| torch:", torch.__version__, "| transformers:", transformers.__version__, "| CUDA:", torch.cuda.is_available())
'
/opt/heretic-v1.4/bin/python -c '
import importlib.metadata as m
print("heretic v1.4:", m.version("heretic-llm"))
'
BIN_DIR=$(dirname "$(find /opt/llama-bin -name llama-quantize -type f | head -n 1)")
echo "llama.cpp ${LLAMA_TAG} binaries ready at: ${BIN_DIR}"
echo "INSTALL_HERETIC_COLAB_OK"
