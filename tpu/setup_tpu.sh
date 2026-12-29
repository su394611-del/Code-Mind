#!/usr/bin/env bash
# One-time setup on a fresh Cloud TPU v5e VM: PyTorch/XLA, Transformers, and the Base model.
# Run from anywhere:  bash ~/codemind/tpu/setup_tpu.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$PATH"

python3 -m pip install --quiet --upgrade pip
python3 -m pip install --quiet "torch~=2.9.0" "torch_xla[tpu]~=2.9.0" \
    -f https://storage.googleapis.com/libtpu-releases/index.html
# The TPU image has Python 3.10; Transformers 5.21+ needs Python 3.11, so use the
# newest 3.10-compatible release (Qwen2 layer_types / hybrid attention supported).
python3 -m pip install --quiet "transformers==5.20.2" safetensors accelerate "huggingface_hub[cli]"

if [ ! -f models/Qwen2.5-Coder-1.5B/config.json ]; then
    hf download Qwen/Qwen2.5-Coder-1.5B --local-dir models/Qwen2.5-Coder-1.5B
fi

PJRT_DEVICE=TPU python3 -c "import torch_xla.runtime as xr; print('TPU chips visible:', xr.global_runtime_device_count())"
