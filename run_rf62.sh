#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
if [ "$#" -lt 1 ]; then echo 'Usage: bash run_rf62.sh /absolute/path/to/prepared_data [trainer options]'; exit 2; fi
DATA="$(cd -- "$1" && pwd)"
shift
cd "$ROOT"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTHONUNBUFFERED=1
exec "${PYTHON:-python}" -m rf62.trainer --data "$DATA" "$@"
