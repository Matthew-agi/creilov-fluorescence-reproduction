#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
if [[ -r deploy/connection.local ]]; then source deploy/connection.local; fi
dir="${CREILOV_REMOTE_DIR:-creilov}"
[[ "$dir" =~ ^[a-zA-Z0-9_./-]+$ ]] || exit 2
if [[ "${1:-}" == "--once" ]]; then exec deploy/ssh-a6000.sh "cd '$dir' && bash deploy/status.sh"; fi
exec deploy/ssh-a6000.sh --tty "cd '$dir' && watch -t -n 10 bash deploy/status.sh"
