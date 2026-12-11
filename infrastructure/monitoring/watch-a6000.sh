#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")/../.."
if [[ -r infrastructure/deployment/connection.local ]]; then source infrastructure/deployment/connection.local; fi
dir="${CREILOV_REMOTE_DIR:-creilov}"
[[ "$dir" =~ ^[a-zA-Z0-9_./-]+$ ]] || exit 2
if [[ "${1:-}" == "--once" ]]; then exec infrastructure/deployment/ssh-a6000.sh "cd '$dir' && bash infrastructure/monitoring/status.sh"; fi
exec infrastructure/deployment/ssh-a6000.sh --tty "cd '$dir' && watch -t -n 10 bash infrastructure/monitoring/status.sh"
