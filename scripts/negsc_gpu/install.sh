#!/usr/bin/env bash
# Environment setup only. Does not launch any experiment or optimizer run.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "${HERE}/../.." && pwd)"
SPEC="${REPO}/environments/negsc-cu121"
VENV="${NEGSC_VENV:-${HOME}/.venvs/negsc}"
UV="${HOME}/.local/bin/uv"
WHEEL="${1:-}"
export UV_HTTP_TIMEOUT=600
export UV_CONCURRENT_DOWNLOADS=4
export DGLBACKEND=pytorch
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
if [[ ! -x "$UV" ]]; then
  mkdir -p "${HOME}/.cache/negsc-setup"
  curl -fLsS --retry 3 https://astral.sh/uv/install.sh -o "${HOME}/.cache/negsc-setup/uv-installer.sh"
  UV_NO_MODIFY_PATH=1 UV_INSTALL_DIR="${HOME}/.local/bin" sh "${HOME}/.cache/negsc-setup/uv-installer.sh"
fi
if [[ ! -x "$VENV/bin/python" ]]; then
  "$UV" python install 3.10.22
  "$UV" venv --python 3.10.22 --seed "$VENV"
fi
"$UV" pip install --python "$VENV/bin/python" 'torch==2.3.0+cu121' 'numpy==1.26.4' --index-url https://download.pytorch.org/whl/cu121
if [[ -n "$WHEEL" ]]; then
  test -f "$WHEEL"
  "$UV" pip install --python "$VENV/bin/python" -r "$SPEC/requirements.txt" "$WHEEL" --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
else
  "$UV" pip install --python "$VENV/bin/python" -r "$SPEC/requirements.txt" --find-links https://data.dgl.ai/wheels/torch-2.3/cu121/repo.html --index-url https://pypi.org/simple --extra-index-url https://download.pytorch.org/whl/cu121 --index-strategy unsafe-best-match
fi
if ! grep -q '^# NEGSC pinned CUDA environment' "$VENV/bin/activate"; then
cat >> "$VENV/bin/activate" <<'NEGSC_ACTIVATION'

# NEGSC pinned CUDA environment
export DGLBACKEND=pytorch
export MPLBACKEND=Agg
export CUBLAS_WORKSPACE_CONFIG=:4096:8
_NEGSC_NVIDIA_LIBS="$(find "$VIRTUAL_ENV/lib" -maxdepth 5 -type d -path '*/nvidia/*/lib' | sort | paste -sd: -)"
export LD_LIBRARY_PATH="${_NEGSC_NVIDIA_LIBS}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
unset _NEGSC_NVIDIA_LIBS
NEGSC_ACTIVATION
fi
source "$VENV/bin/activate"
"$UV" pip check --python "$VENV/bin/python"
mkdir -p "$REPO/outputs/server_setup_2026-12-09"
"$UV" pip freeze --python "$VENV/bin/python" > "$REPO/outputs/server_setup_2026-12-09/requirements-linux.lock.txt"
"$VENV/bin/python" -m ipykernel install --user --name negsc --display-name 'Python (NEGSC CUDA)'
"$VENV/bin/python" "$HERE/verify_gpu.py" --repo "$REPO" --out "$REPO/outputs/server_setup_2026-12-09"
