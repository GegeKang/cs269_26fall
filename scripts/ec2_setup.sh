#!/bin/bash
# Set up a fresh EC2 GPU instance (AWS Deep Learning AMI, Ubuntu 22.04, NVIDIA driver >= 550).
# Usage: bash scripts/ec2_setup.sh            # student/baseline jobs
#        bash scripts/ec2_setup.sh --vllm     # also the vLLM env for the AgentPex job
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"; }
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
# uv-managed Python ships its headers (vLLM's Triton kernels compile against Python.h)
uv venv -q --python-preference only-managed --python 3.12 .venv
uv pip install -q --python .venv/bin/python -r requirements.txt --torch-backend=auto
.venv/bin/python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
if [ "${1:-}" = "--vllm" ]; then
  # Pinned versions known to work (torch cu128 runs on drivers >= 525 via minor-version compatibility)
  uv venv -q --python-preference only-managed --python 3.12 .venv-vllm
  uv pip install -q --python .venv-vllm/bin/python "vllm==0.11.0" "transformers==4.57.1" --torch-backend=cu128
  .venv-vllm/bin/python -c "import vllm, torch; assert torch.cuda.is_available(); print('vllm', vllm.__version__)"
fi
echo "setup done"
