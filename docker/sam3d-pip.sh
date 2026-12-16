#!/usr/bin/env bash
set -euo pipefail

pip() {
    if [[ "${1:-}" != install ]]; then
        command pip "$@"
        return
    fi

    (
        # Keep verified downloads and compiled wheels outside the application image.
        unset PIP_NO_CACHE_DIR
        export PIP_CACHE_DIR=/var/cache/sam3d-pip
        local log status expected
        log=$(mktemp)
        trap 'rm -f "$log"' EXIT

        if command pip --log "$log" "$@"; then
            return 0
        else
            status=$?
        fi
        if ! grep -Fq 'DO NOT MATCH THE HASHES' "$log"; then
            return "$status"
        fi
        expected=$(awk '/Expected sha256/{print $NF; exit}' "$log")
        if [[ "$expected" =~ ^[0-9a-f]{64}$ ]]; then
            grep -F 'Found link ' "$log" | grep -F "#sha256=$expected" | tail -n 3 >&2 || true
        fi
        echo "Wheel checksum mismatch. Retrying once with a fresh download and the original checksum." >&2
        command pip --no-cache-dir "$@"
    )
}
export -f pip

exec "$@"
