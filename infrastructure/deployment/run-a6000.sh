#!/usr/bin/env bash
set -Eeuo pipefail
cd "${CREILOV_ROOT:-$(dirname "$0")/../..}"
run_dir="${CREILOV_RUN_DIR:-runs/implementation}"
printf "%s\n" "$run_dir" > active-run-dir
export PATH="$HOME/.local/bin:$PATH" PYTHONUNBUFFERED=1 MPLBACKEND=Agg HF_HUB_DISABLE_XET=1
stage=bootstrap
status() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$*" | tee status; }
trap 'rc=$?; status "FAILED $stage (exit $rc)"; exit "$rc"' ERR
status "$stage"
command -v uv || (curl -fsSL https://astral.sh/uv/install.sh | sh)
uv sync --locked --python 3.11
.venv/bin/python -c 'import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
run_stage() { stage="$*"; status "RUNNING $stage"; .venv/bin/python -m implementation "$@" --run "$run_dir" --fast; }
case "${1:-}" in
  "") run_stage prepare; run_stage reward; run_stage holdout; run_stage sft --panel archived --gradient-scope optimizer ;;
  --resume-holdout) run_stage holdout; run_stage sft --panel archived --gradient-scope optimizer ;;
  --resume-ppo) test -s "$run_dir/sft.pt" ;;
  *) echo "Unknown restart argument: $1" >&2; exit 2 ;;
esac
run_stage ppo --gradient-scope optimizer
for arm in base sft ema-0 ema-1 released; do
  run_stage evaluate --arm "$arm" --samples 1000 --mutations 5 --archived-overshoot
done
run_stage report
status COMPLETE
