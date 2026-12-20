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
context="${QALT_NANO_CONTEXT:-131072}"
case "$context" in
    131072|262144) ;;
    *) echo "QALT_NANO_CONTEXT must be 131072 or 262144" >&2; exit 2 ;;
esac
"$nvcc" -DQALT_NANO_CONTEXT="$context" -std=c++17 -O3 -arch=sm_86 "${includes[@]}" -Xcompiler=-fPIC \
    --shared --cudart=shared "$here/nano.cu" -lcublas -o "${1:-$here/libnano.so}"
