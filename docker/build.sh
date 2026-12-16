#!/usr/bin/env bash
set -euo pipefail

context="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
image="${IMAGE:-registry.rcp.epfl.ch/imos-ke/3d-inference:v0.2.0}"
output=--load
staged=false
stage=
while [[ $# -gt 0 ]]; do
    case "$1" in
        --push) output=--push; shift ;;
        --staged|--stage)
            mode=$1
            shift
            if [[ "$mode" == --staged && ( $# -eq 0 || "$1" == -* ) ]]; then
                staged=true
                continue
            fi
            stage=${1:-}
            case "$stage" in
                sam3d|trellis|trellis2) ;;
                *) printf 'Expected model stage: sam3d, trellis, or trellis2\n' >&2; exit 2 ;;
            esac
            shift
            ;;
        -h|--help)
            printf 'Usage: %s [--push] [--staged | --stage {sam3d|trellis|trellis2}] [buildx options]\n' "$0"
            exit 0
            ;;
        *) break ;;
    esac
done

build() {
    docker buildx build --platform linux/amd64 \
        --build-arg "LDAP_USERNAME=${LDAP_USERNAME:-ke}" \
        --build-arg "LDAP_GROUPNAME=${LDAP_GROUPNAME:-imos}" \
        --build-arg "LDAP_UID=${LDAP_UID:-308061}" \
        --build-arg "LDAP_GID=${LDAP_GID:-79821}" \
        --build-arg "MAX_JOBS=${MAX_JOBS:-4}" \
        "$@" "$context"
}

if [[ -n "$stage" ]]; then
    if [[ "$staged" == true || "$output" == --push ]]; then
        printf '%s\n' '--stage only warms the build cache. Use --staged --push for the final image.' >&2
        exit 2
    fi
    build --target "$stage" --output=type=cacheonly "$@"
    exit
fi

if [[ "$staged" == true ]]; then
    failed=()
    for model in trellis trellis2 sam3d; do
        printf 'Building %s stage into cache\n' "$model"
        if ! build --target "$model" --output=type=cacheonly "$@"; then
            failed+=("$model")
        fi
    done
    if (( ${#failed[@]} )); then
        printf 'Model stages failed: %s\n' "${failed[*]}" >&2
        exit 1
    fi
fi
build "$output" --tag "$image" "$@"
