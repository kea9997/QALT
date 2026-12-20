#!/usr/bin/env bash
set -eu

here=$(cd "$(dirname "$0")" && pwd)
: "${CUDA_HOME:=/usr/local/cuda}"
nvcc="$CUDA_HOME/bin/nvcc"
if [[ ! -x "$nvcc" ]]; then
    echo "Cannot run $nvcc. Set CUDA_HOME to your CUDA toolkit directory." >&2
    exit 1
fi

includes=(-I"$here/../src")
if [[ -d "$CUDA_HOME/include/cccl" ]]; then
    includes+=(-I"$CUDA_HOME/include/cccl")
fi
"$nvcc" -std=c++17 -O3 -arch=sm_86 "${includes[@]}" -Xcompiler=-fPIC \
    --shared --cudart=shared "$here/nano.cu" -lcublas -o "${1:-$here/libnano.so}"
