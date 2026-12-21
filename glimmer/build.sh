#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
: "${CUDA_HOME:=/usr/local/cuda}"
out=$(mktemp ./kernels.so.XXXXXX)
trap 'rm -f "$out"' EXIT
"$CUDA_HOME/bin/nvcc" -O3 -std=c++17 -arch=sm_86 -Xcompiler=-fPIC -shared -lineinfo kernels.cu planes.cu rank.cu selector.cpp -o "$out"
chmod 755 "$out"
mv "$out" kernels.so
