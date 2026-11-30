#!/usr/bin/env bash
set -eu
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 FASTA LOG_FILE" >&2
    exit 2
fi
exec python3 "$(dirname "$0")/run_colabfold.py" "$1" "${OUTPUT_DIR:-predictions}" --gpus 0 >>"$2" 2>&1
