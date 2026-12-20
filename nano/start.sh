#!/usr/bin/env bash
# One command from a source checkout. Never installs a driver or downloads weights.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build_only=false
if [[ ${1:-} == --build-only ]]; then build_only=true; shift; fi
py=${PYTHON:-python3}
"$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3,11) else "Python 3.11+ required")'
if [[ -z ${CUDA_HOME:-} ]]; then
    if command -v nvcc >/dev/null; then
        CUDA_HOME=$(dirname "$(dirname "$(readlink -f "$(command -v nvcc)")")")
    elif [[ -x /usr/local/cuda-13.2/bin/nvcc ]]; then CUDA_HOME=/usr/local/cuda-13.2
    else CUDA_HOME=/usr/local/cuda
    fi
fi
export CUDA_HOME
[[ -x "$CUDA_HOME/bin/nvcc" ]] || { echo "Set CUDA_HOME to the CUDA 13.2 toolkit." >&2; exit 1; }
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -z ${CUDA_VISIBLE_DEVICES+x} ]]; then
    opts=()
    if "$build_only"; then opts+=(--inspect); fi
    CUDA_DEVICE_ORDER=PCI_BUS_ID
    CUDA_VISIBLE_DEVICES=$("$py" "$here/hardware.py" "${opts[@]}")
    export CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES
else
    echo "Using the caller's CUDA_VISIBLE_DEVICES. Check that it maps two free RTX 3090s."
fi
if ! "$build_only"; then
    export NANO_MODEL_PATH=${NANO_MODEL_PATH:-$here/../models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf}
    export NANO_MTP_PATH=${NANO_MTP_PATH:-$here/../models/mtp.gguf}
    [[ -r "$NANO_MODEL_PATH" ]] || { echo "Set NANO_MODEL_PATH to your Nano IQ3_XXS GGUF." >&2; exit 1; }
    if [[ ! -r "$NANO_MTP_PATH" && " $* " != *" --no-mtp "* && " $* " != *" --dflash2 "* ]]; then
        echo "Set NANO_MTP_PATH to the matching head or pass --no-mtp." >&2; exit 1
    fi
fi
venv="$here/.venv"
if [[ ! -x "$venv/bin/python" ]]; then "$py" -m venv "$venv"; fi
"$venv/bin/python" -c 'import regex' 2>/dev/null || "$venv/bin/python" -m pip install regex
case "${QALT_NANO_CONTEXT:-131072}" in
    131072) lib="$here/libnano.so" ;;
    262144) lib="$here/libnano-256k.so" ;;
    *) echo "QALT_NANO_CONTEXT must be 131072 or 262144" >&2; exit 2 ;;
esac
if [[ ! -s "$lib" ]] || "$build_only" || [[ -n $(find "$here" "$here/../src" -maxdepth 1 \( -name '*.cu' -o -name '*.cuh' -o -name '*.hpp' -o -name 'build.sh' \) -newer "$lib" -print -quit) ]]; then
    (cd "$here/.." && "$venv/bin/python" -m unittest discover -s tests -p 'test_nano*.py')
    tmp=$(mktemp "$here/libnano.XXXXXX.so")
    trap 'rm -f "$tmp"' EXIT
    bash "$here/build.sh" "$tmp"
    mv "$tmp" "$lib"
fi
"$venv/bin/python" -c 'import ctypes,sys; ctypes.CDLL(sys.argv[1])' "$lib"
if "$build_only"; then echo "Nano library ready"; exit 0; fi
export NANO_LIB="${NANO_LIB:-$lib}"
exec "$venv/bin/python" "$here/endpoint.py" "$@"
