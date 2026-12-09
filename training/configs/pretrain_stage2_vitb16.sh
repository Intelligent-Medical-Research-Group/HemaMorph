#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -eq 0 ] && [ -z "${MODEL:-}" ]; then
  exec bash "${SCRIPT_DIR}/pretrain_stage2.sh" vitb16
fi
exec bash "${SCRIPT_DIR}/pretrain_stage2.sh" "$@"

