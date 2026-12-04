#!/usr/bin/env bash
set -euo pipefail
HERE=$(cd -- "$(dirname -- "$0")" && pwd)
ROOT="$HOME/ICA-CA-E2"
PY="$HOME/llvip_env/bin/python"
test -d "$ROOT/scripts"; test -d "$ROOT/jobs"; test -x "$PY"
for spec in 'evaluate_e2.py scripts/evaluate_e2.py' 'eval_e2.pbs jobs/eval_e2.pbs'; do
  read -r src dst <<< "$spec"
  if [[ -e "$ROOT/$dst" ]] && ! cmp -s "$HERE/$src" "$ROOT/$dst"; then
    echo "Existing different file: $ROOT/$dst; refusing overwrite" >&2; exit 1
  fi
done
cd "$HERE"
"$PY" -m unittest -v test_evaluator.py
"$PY" -m py_compile evaluate_e2.py
bash -n eval_e2.pbs
for spec in 'evaluate_e2.py scripts/evaluate_e2.py' 'eval_e2.pbs jobs/eval_e2.pbs'; do
  read -r src dst <<< "$spec"
  if [[ ! -e "$ROOT/$dst" ]]; then cp "$HERE/$src" "$ROOT/$dst"; fi
done
echo 'Installed evaluation scripts. No training files or checkpoints changed. No job submitted.'
