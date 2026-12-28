#!/usr/bin/env bash
# Start a local Clip Lab instance with the benchmarked FP32 CPU profile.
set -euo pipefail

root_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root_dir"

python_bin=${PICKVIZ_PYTHON:-python3}
cache_dir="$root_dir/cache/clip-lab-openvino"
source_path="$root_dir/pbbase/models/bgr_pack.cpp"
packer_path="$cache_dir/libpickviz_pack.so"
mkdir -p -- "$cache_dir"

if [[ ! -f "$packer_path" || "$source_path" -nt "$packer_path" ]]; then
    build_path=$(mktemp "$cache_dir/libpickviz_pack.XXXXXX")
    trap 'rm -f -- "$build_path"' EXIT
    c++ -std=c++17 -O3 -fPIC -shared "$source_path" -o "$build_path"
    mv -f -- "$build_path" "$packer_path"
    trap - EXIT
fi

export PICKVIZ_DEVICE=cpu
export PICKVIZ_PLAYER_BACKEND=${PICKVIZ_PLAYER_BACKEND:-openvino}
export PICKVIZ_BALL_BACKEND=${PICKVIZ_BALL_BACKEND:-openvino}
if [[ "$PICKVIZ_PLAYER_BACKEND" == openvino ]]; then
    export PICKVIZ_CLIP_LAB_PLAYER_IMGSZ=${PICKVIZ_CLIP_LAB_PLAYER_IMGSZ:-960}
fi
export PICKVIZ_CPU_PACKER="$packer_path"
export PICKVIZ_OPENVINO_STATIC_SHAPES=1
export PICKVIZ_OPENVINO_EXPORT_CACHE="${PICKVIZ_OPENVINO_EXPORT_CACHE:-$cache_dir/exports}"
export PICKVIZ_OPENVINO_WARMUP="${PICKVIZ_OPENVINO_WARMUP:-1}"

exec "$python_bin" -u frontend/serve.py
