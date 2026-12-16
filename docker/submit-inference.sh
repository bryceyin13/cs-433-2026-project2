#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage: %s JOB_NAME {trellis-single|trellis-multi|trellis2|sam3d} [INFERENCE_ARGS...]\n' "$0"
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi
if [[ $# -lt 2 ]]; then
    usage >&2
    exit 2
fi

job_name=$1
group=$2
shift 2
case "$group" in
    trellis-single|trellis-multi) model=trellis ;;
    sam3d|trellis2) model=$group ;;
    *) usage >&2; exit 2 ;;
esac

project="${RUNAI_PROJECT:-imos-ke}"
image="${IMAGE:-registry.rcp.epfl.ch/imos-ke/3d-inference:v0.2.0}"
project_root="${PROJECT_ROOT:-/mnt/scratch/imos-students/ke}"
script="${INFERENCE_SCRIPT:-$project_root/scripts/benchmark.py}"

runai submit --name "$job_name" \
    -p "$project" \
    --image "$image" \
    --gpu 1.0 \
    --node-pools "${NODE:-default}" \
    --existing-pvc "claimname=${SCRATCH_PVC:-imos-scratch},path=/mnt/scratch" \
    --large-shm \
    --working-dir "$project_root" \
    --command -- /usr/bin/env "PROJECT_ROOT=$project_root" \
    model-env "$model" exec python -u "$script" infer "$group" "$@"

printf 'Submitted: %s\nLogs: runai logs -f %s -p %s\nStatus: runai describe job %s -p %s\n' \
    "$job_name" "$job_name" "$project" "$job_name" "$project"
