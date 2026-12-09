NEGSC dedicated GPU environment

Purpose: prepare and verify dependencies only. No experiment is started.
Python: 3.10.22; Torch 2.3.0+cu121; DGL 2.2.0+cu121; NumPy 1.26.4.
Requirements for SciPy/NetworkX use versions supporting Python 3.10.
Original baseline and experimental training source remain unchanged.

Install from repository root:
  bash scripts/negsc_gpu/install.sh /path/to/dgl-2.2.0+cu121-cp310-cp310-manylinux1_x86_64.whl

If DGL's official HTTPS wheel service works again, omit the wheel argument.
The current setup recovered the matching wheel from the project's previous
Ubuntu uv cache, verified every original RECORD digest, and kept all package
contents unchanged. Wheel and provenance remain in ~/.cache/negsc-setup/wheelhouse.
They are not vendored into Git.

Activate in every new SSH shell:
  source ~/.venvs/negsc/bin/activate

Check installed dependencies:
  ~/.local/bin/uv pip check --python ~/.venvs/negsc/bin/python

Repeat installation verification (no optimizer steps or experiment runs):
  python scripts/negsc_gpu/verify_gpu.py --repo "$PWD" --out outputs/server_setup_2026-12-09

Inspect the setup report and exact resolved dependency snapshot:
  cat outputs/server_setup_2026-12-09/environment_verification.json
  cat outputs/server_setup_2026-12-09/requirements-linux.lock.txt

Start Jupyter only if needed (this setup registers the NEGSC kernel but does
not launch a server):
  python -m jupyterlab --no-browser --ip=127.0.0.1 --allow-root

Stage 1 and Stage 2 use the separate endpoint-pilot runbook. Stage 3 remains gated.
