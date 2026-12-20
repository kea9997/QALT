# QALT Native · Mistral Nano on two RTX 3090s

[English](../README.md) · [한국어](../README_KO.md) · [Linux multi-GPU](../docs/LINUX_MULTIGPU.md)

**NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS** runs with a 131,072-token context, greedy decoding and an MTP head. The backend supports an optional DFlash-2 drafter, prefix caching and dynamic VRAM lending. The measured system used two RTX 3090s (`sm_86`), PCIe 4.0 x8 per card, no P2P and 300 W per GPU.

All Nano code lives under `nano/`. It includes shared headers from `src/` unchanged. There are zero changes to the Windows/RTX 5090 build or runtime and the `linux3090/` DeepSeek 1214 files.

## Build and run

Use Linux x86-64, two 24 GB RTX 3090s, CUDA 13.2 with cuBLAS, a compatible NVIDIA driver, a C++17 host compiler, Python 3.11+ and `regex`. Run from the repository root. Supply the target GGUF and matching MTP head separately. The loader checks both tensor layouts.

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
python3 -m pip install regex
bash nano/build.sh

export NANO_MODEL_PATH="$PWD/models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf"
export NANO_MTP_PATH="$PWD/models/mtp.gguf"
python3 nano/endpoint.py --model-path "$NANO_MODEL_PATH" --mtp-path "$NANO_MTP_PATH"
```

`build.sh` defaults to `/usr/local/cuda` and writes `nano/libnano.so`. Pass an output path as its first argument. Set `NVCC_PREPEND_FLAGS=-DNANO_PROFILE` for a build with three extra profiling functions.

The single-request server listens on `127.0.0.1:18196` by default. It exposes `/health`, `/v1/models` and OpenAI-compatible `/v1/chat/completions` for non-streaming text at temperature 0. Keep the unauthenticated server on a trusted interface when setting `--host` and `--port`. Prompt and output together must fit the context.

```bash
curl -s http://127.0.0.1:18196/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano-uncensored","messages":[{"role":"user","content":"What is 6 times 7?"}],"temperature":0,"max_tokens":128}'
```

- MTP is on by default. Use `--no-mtp` for the target alone or `--dflash2 --draft-width 3` for DFlash-2. Allowed widths are 1 (default), 3 and 7. DFlash-2 disables prefix caching.
- Use `--exact-prefill` to disable fast tensor prefill. In MTP and plain modes, send `"prefix_cache": false` to disable prefix reuse for a request.
- Python callers can use `Engine.lend(mib)` between requests to target free MiB on GPU 1 by moving expert weights to host memory. Call `lend(0)` to restore them. The return values are free MiB and bytes on loan.

Explicit paths take precedence over environment variables. Defaults below are relative to the working directory for GGUF files and the module directory for the library and drafter.

| Engine argument | Environment | Default |
|---|---|---|
| `model_path` | `NANO_MODEL_PATH` | `NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf` |
| `mtp_path` | `NANO_MTP_PATH` | `mtp.gguf` |
| `lib_path` | `NANO_LIB` | `nano/libnano.so` |
| `dflash_path` | `NANO_DFLASH_PATH` | `nano/tensor/model.safetensors` |

## Unit tests and benchmarks

Stop the server before running GPU tests. The four standalone tests use synthetic inputs. The benchmark requires the model and MTP paths above.

```bash
mkdir -p build/nano
for wave in 1 2 3 4; do
  "$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -arch=sm_86 -Isrc -I"$CUDA_HOME/include/cccl" \
    --cudart=shared "nano/test_wave$wave.cu" -lcublas -o "build/nano/test_wave$wave" || exit 1
done
for wave in 1 2 3 4; do
  "build/nano/test_wave$wave" || exit 1
done
```

Run both libraries from the same checkout. Supply a compatible baseline library for the first command. Add `--no-128k` to both runs to skip the two longest cases. The CPU comparison checks prompt hashes before comparing token IDs.

```bash
python3 nano/bench.py run build/nano/base.so build/nano/base.json
python3 nano/bench.py run nano/libnano.so build/nano/wave4.json
python3 nano/bench.py compare build/nano/base.json build/nano/wave4.json
```

## Wave 1–4

| Wave | Changes |
|---|---|
| 1 | Batched top-2048 selection, CUDA Graph restore, last-row MTP, asynchronous dual output, fused Q8 projections and split KV planes. |
| 2 | Double-buffered SM86 `cp.async` tiles, direct FP16 expert inputs, FP32 router, parallel convolution and pipelined 32K mirroring. |
| 3 | Dual-GPU full-vocabulary MTP, four-head split-K attention, fused mixture reduction, small-batch tuning and reusable ctypes buffers. |
| 4 | Contiguous expert intermediates, deterministic `BlockScan` scheduling, coalesced IQ loads, fused Q8 vocabulary argmax, graphed dual output and vectorized index selection. |

## Controlled A/B results

The original `bench_ab.py` runs used fixed prompts and MTP. Wave 4 matched Wave 3 in **14/14 cases** (100% of 1,853 greedy output tokens). Prefix cache, MTP vs. plain decoding and VRAM loan/restore checks passed. The CUDA 13.2 builds reported **0 register spills**. The portable runner reads code excerpts from this checkout, so its code prompts can differ from the original inputs.

PP measures prompt processing and TG measures generation after the first token. Both are in tok/s. Each column shows Base → Wave 3 → Wave 4.

| Case | PP (tok/s) | TG (tok/s) |
|---|---:|---:|
| `short_48` | 272.9 → 585.3 → 712.3 | 113.3 → 119.0 → 124.0 |
| `ctx_79` | 396.1 → 411.1 → 449.8 | 133.1 → 133.0 → 141.4 |
| `ctx_256` | 1,192.5 → 1,278.6 → 1,635.9 | 122.0 → 138.9 → 146.5 |
| `ctx_512` | 1,499.5 → 1,686.0 → 2,121.9 | 125.9 → 145.1 → 139.2 |
| `ctx_2047` | 1,975.5 → 2,188.0 → 2,474.8 | 87.2 → 123.8 → 129.2 |
| `ctx_2048` | 2,043.5 → 2,513.0 → 2,888.5 | 95.7 → 129.3 → 128.8 |
| `ctx_4096` | 2,261.4 → 2,725.0 → 2,923.2 | 93.2 → 128.2 → 138.3 |
| `ctx_8192` | 2,208.1 → 2,528.9 → 2,926.0 | 92.3 → 121.6 → 126.1 |
| `needle_16k` | 2,701.8 → 3,324.9 → 3,559.0 | 83.3 → 138.5 → 124.0 |
| `code_16k` | 2,333.6 → 2,755.4 → 3,244.6 | 78.6 → 122.6 → 127.5 |
| `needle_32k` | 2,748.7 → 3,445.9 → 3,669.6 | 85.5 → 113.2 → 122.3 |
| `needle_64k` | 2,730.0 → 3,426.9 → 3,596.9 | 81.0 → 126.3 → 116.3 |
| `needle_128k` | 2,587.3 → 3,143.1 → 3,299.5 | 76.8 → 108.0 → 132.1 |
| `code_128k` | 2,133.8 → 2,484.6 → 2,798.7 | 68.6 → 109.9 → 150.1 |

In a separate live end-to-end test, the server retrieved `L42-703` from 130,944 input tokens at **3,311.4 PP / 136.5 TG**. It passed **8/8 Python coding tasks**.
