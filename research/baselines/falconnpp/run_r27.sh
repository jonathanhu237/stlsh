#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
exec bash run_r27.sh run falconnpp "$@"
