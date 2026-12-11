#!/usr/bin/env bash
set -Eeuo pipefail
cd "${CREILOV_ROOT:-$(dirname "$0")/..}"
run_dir="${CREILOV_RUN_DIR:-run-fast}"
printf "%s\n" "$run_dir" > active-run-dir
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 MPLBACKEND=Agg HF_HUB_DISABLE_XET=1
stage=bootstrap
status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee status; }
trap 'rc=$?; status "FAILED $stage (exit $rc)"; exit "$rc"' ERR
status "$stage"
command -v uv || (curl -fsSL https://astral.sh/uv/install.sh | sh)
uv sync --locked --python 3.11
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
run_stage() { stage="$*"; status "RUNNING $stage"; .venv/bin/python reproduce.py "$@" --run "$run_dir" --fast; }
case "${1:-}" in
  "") run_stage prepare; run_stage reward; run_stage holdout; run_stage sft --panel archived ;;
  --resume-holdout) run_stage holdout; run_stage sft --panel archived ;;
  --resume-ppo) test -s "$run_dir/sft.pt" ;;
  *) echo "Unknown restart argument: $1" >&2; exit 2 ;;
esac
run_stage ppo
for arm in base sft ema-0 ema-1 released; do
  run_stage evaluate --arm "$arm" --samples 1000 --mutations 5
done
run_stage report
status COMPLETE
