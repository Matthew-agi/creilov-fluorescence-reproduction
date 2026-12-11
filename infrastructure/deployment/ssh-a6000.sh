#!/usr/bin/env bash
set -eu
config="$(dirname "$0")/connection.local"
if [[ -r "$config" ]]; then source "$config"; fi
: "${CREILOV_SSH_TARGET:?Set CREILOV_SSH_TARGET to your SSH host or alias}"
opts=(-o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new)
if [[ -n "${CREILOV_SSH_KEY:-}" ]]; then opts+=(-i "$CREILOV_SSH_KEY" -o IdentitiesOnly=yes); fi
if [[ "${1:-}" == "--tty" ]]; then opts+=(-t); shift; fi
exec ssh "${opts[@]}" "$CREILOV_SSH_TARGET" "$@"
