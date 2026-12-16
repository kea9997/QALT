#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
CUDA_HOME=${CUDA_HOME:?Set CUDA_HOME to your NVIDIA CUDA 13.2 toolkit}
export PATH=$CUDA_HOME/bin:$PATH
if [ -d "$CUDA_HOME/lib64" ]; then CUDA_LIB="$CUDA_HOME/lib64"; else CUDA_LIB="$CUDA_HOME/lib"; fi
mkdir -p bin
g++ -std=c++17 -O3 -fPIC -march=znver3 -Ilinux -c src/worker.cpp -o bin/worker.o
nvcc -arch=sm_86 -std=c++17 -O3 -DNDEBUG -DTWIN_BUILD -DTWIN_BLAS -DNOMINMAX -Ilinux -Xcompiler=-fPIC -c src/core.cu -o bin/core.o
g++ -std=c++17 -O3 -fPIC -Ilinux -I"$CUDA_HOME/include" -c linux/qalt_posix.cpp -o bin/io.o
g++ -shared -Wl,-z,defs -o bin/libqalt_turbo.so bin/{core,worker,io}.o -L"$CUDA_LIB" -Wl,-rpath,"$CUDA_LIB" -lcublas -lcudart -pthread
