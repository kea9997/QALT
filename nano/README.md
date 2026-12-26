# QALT Native · Mistral Nano on two RTX 3090s

[English](../README.md) · [한국어](../README_KO.md) · [Linux multi-GPU](../docs/LINUX_MULTIGPU.md)

**Run Mistral Nano 95B with up to 256K context on two 24 GB RTX 3090s.** The Linux launcher defaults to 128K. The experimental 256K profile uses `QALT_NANO_CONTEXT=262144`.

[Build and run](#build-and-run) · [256K results and data](../docs/NANO_256K.md) · [Earlier 128K benchmarks](#controlled-ab-results)

## Truth Benchmark 200

[Official submission #80](https://github.com/yunjingyu/TruthBenchmark-Results/issues/80) scored **181/200 (90.5%)** with Mistral Nano 95B IQ3_XXS + MTP on two RTX 3090s (Linux, SM86). Decode speed was **132.4 tok/s weighted** and **134.6 tok/s mean**, matching the top IQ3 Nano score at about 1.5× the speed. The run reported `limits=0`, `loops=0` and `flags: []`.

| Math | Coding | Science | IFEval |
|---:|---:|---:|---:|
| 48/50 | **42/50** | 44/50 | 47/50 |

See [GPU sampling and guards](#gpu-sampling-and-guards) for the v1.10.0 API changes. The [256K benchmarks](../docs/NANO_256K.md) below used a separate set of requests.

| 256K profile · IQ3_XXS + MTP | Prefill | Decode |
|---|---:|---:|
| 12 completed requests · mean | — | **195.4 tok/s** |
| CUDA source · 16,384 input tokens | **4,159.0 tok/s** | 169.2 tok/s |
| CUDA source · 262,016 input tokens | 2,620.0 tok/s | 125.4 tok/s |

The two code tests force 128 output tokens with no prefix reuse. The 12 shorter requests run until completion. The test host used PCIe 4.0 ×8 per card and a 300 W limit on each GPU.

[Share a benchmark from your hardware](https://github.com/kea9997/QALT/issues/new?template=benchmark.md).

Use prefix caching for repeated prompts or lend VRAM to another application between requests with `Engine.lend(mib)`. The Nano build lives under `nano/` and uses shared headers from `src/`. You can install it independently of the Windows engine and the Linux DeepSeek build.

## Build and run

Use Linux x86-64, two 24 GB RTX 3090s, CUDA 13.2 with cuBLAS, a compatible NVIDIA driver, a C++17 compiler and Python 3.11+ with venv and pip. Run commands from the repository root.

### Optional 256K window on two RTX 3090s

Run `QALT_NANO_CONTEXT=262144 bash nano/start.sh` for the experimental 256K
MTP profile. The launcher keeps a separate `libnano-256k.so` and defaults to
128K. An explicit `NANO_LIB` takes priority. Check `/health` for the actual
window. Input, tools, reasoning and output share the 262,144-token limit.

The extra KV planes cost 640 MiB on GPU 0 and 800 MiB on GPU 1 with MTP.
For requests reserving at most 131,072 positions the engine borrows unused
space in those planes for extra dense replicas. The first short decode after
a long run may need to reload those replicas. Set `QALT_NO_KV_REUSE=1`
before startup to disable this optimization. For manual CUDA tests, pass
`-DQALT_NANO_CONTEXT=262144` when compiling the wave binaries. With both GPUs idle and the model paths
exported, run `python3 nano/check_context.py` to check a full-window
request followed by short uncached and cached continuations.

During routed decode, the dense GPU writes FP32 activations to mapped
host memory and reads the expert result directly. The expert GPU captures
one copy in each direction in its CUDA graph. Both streams wait on CUDA
events before consuming a slot. This adapts the [mapped-host exchange in
AmpereXceed v0.6.0](https://github.com/wjsghk7664/AmpereXceed/blob/312f9c3/src/mistral5/mistral5_engine.cu#L4323-L4353)
to QALT's layer split. Four query heads share KV loads during causal and
indexed prefill. The IQ3_XXS and IQ3_S expert kernels expand both weight
blocks into register fragments before multiplying the routed input panels.

In dual-GPU MTP mode, the draft head scores 4,096 vocabulary rows first.
A peak logit of 27 or more selects a proposal. For lower peaks, v1.10.0 reuses the best result from those rows
and scores only the remaining vocabulary. This empirical threshold is specific to the Nano profile.
The target still scores the entire vocabulary and verifies every proposal.
At a forced reasoning boundary the draft advances its KV state directly
and proposes the closing token. Set `QALT_FULL_DRAFT=1` before launch
to disable the 4,096-row shortcut. Leave `QALT_DRAFT_65K` unset for the
full-vocabulary comparison.

### One-command launcher

**Already have the exact two files?** Set `NANO_MODEL_PATH` to the target and `NANO_MTP_PATH` to the prepared head, then run `bash nano/start.sh`. For a first run without MTP, download just the target into `models/` and run `bash nano/start.sh --no-mtp`.

### Reproduce the benchmark model

The benchmark used a specific IQ3_XXS model and a **repacked** MTP head. Renaming the downloaded draft will fail the layout check. The steps below are available on the main branch after v1.4.0. They require Python 3.11+, curl and about 50 GB of disk space for the weights during preparation. Allow extra space for the build. Review each model publisher's terms before downloading.

| File | Source | Size |
|---|---|---:|
| Target · IQ3_XXS | [Xylolabs GGUF](https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/blob/3c8aad563d0eafdd7f544d0bc256935d990167b9/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf) | 40.60 GB |
| Original draft | [mudler MTP](https://huggingface.co/mudler/NemoChonk-Nano-95B-A7B-Uncensored-APEX-GGUF/blob/4d69ec567a57bdddb5a968d0e701b4db5bc5d5c5/mtp-NemoChonk-Nano-95B-A7B-Preview.gguf) | 5.11 GB |
| Prepared head · `models/mtp.gguf` | Generated locally using the target embedding and output tensors | 3.60 GB |

From the root of a fresh checkout, run each command after the previous one succeeds. The helper checks SHA-256 hashes of both inputs and the final head. It leaves existing output intact. The launcher creates a Python environment in `nano/.venv` and installs `regex` on first use.

```bash
mkdir -p models
curl -fL --retry 3 -C - -o models/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf \
  "https://huggingface.co/Xylolabs/NemoChonk-Nano-95B-A7B-Preview-Uncensored-GGUF/resolve/3c8aad563d0eafdd7f544d0bc256935d990167b9/NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf"
curl -fL --retry 3 -C - -o models/mtp-NemoChonk-Nano-95B-A7B-Preview.gguf \
  "https://huggingface.co/mudler/NemoChonk-Nano-95B-A7B-Uncensored-APEX-GGUF/resolve/4d69ec567a57bdddb5a968d0e701b4db5bc5d5c5/mtp-NemoChonk-Nano-95B-A7B-Preview.gguf"
python3 nano/prepare_mtp.py
QALT_NANO_CONTEXT=262144 bash nano/start.sh
```

The expected SHA-256 of `models/mtp.gguf` is `ef632084830035f28f2549cc998793f54fe0507e84c4acdb3f9cff484b8974f8`. For nonstandard file locations, see `python3 nano/prepare_mtp.py --help`. Keep both the target and prepared head available when launching the model.

### GPU selection

The launcher detects CUDA and picks the two RTX 3090s with the most free VRAM. It assigns the card with more headroom to logical GPU 1. The automatic check requires 23,000 and 23,500 MiB free respectively. Set `CUDA_VISIBLE_DEVICES` to select your own pair and take responsibility for free memory. Set `CUDA_HOME` if your toolkit is outside the detected locations.

- `bash nano/start.sh --build-only` runs the CPU tests and rebuilds the shared library without loading weights. Subsequent launches reuse the library until its sources change.
- `bash nano/start.sh --no-mtp` runs the target alone. The model loader checks tensor names, shapes and layout.
- For a manual build, run `python3 -m pip install regex`, `bash nano/build.sh` and `python3 nano/endpoint.py` with the same model variables. Add the CUDA `lib64` or `lib` directory to `LD_LIBRARY_PATH` if needed. Use `NVCC_PREPEND_FLAGS=-DNANO_PROFILE` for profiling builds.

### Streaming and tools

The single-request server listens on `127.0.0.1:18196` by default. Keep it on loopback. Chat has no built-in authentication. Check readiness at `/health` and the model ID at `/v1/models`. A request and its response share 131,072 tokens by default or 262,144 with the 256K build.

```bash
curl -N http://127.0.0.1:18196/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"mistral-5-nano-uncensored","messages":[{"role":"user","content":"What is 6 times 7?"}],"temperature":0,"max_tokens":128,"stream":true,"stream_options":{"include_usage":true}}'
```

Omit `stream` for a single JSON reply with timings. The streaming endpoint sends UTF-8 text as server-sent events, a finish reason, optional usage and timing data, then `[DONE]`. An error after streaming begins appears in an `error` event payload. JSON object and JSON schema requests guide the model. Validate returned data in your client.

### GPU sampling and guards

QALT v1.10.0 ships the Nano v1.9.0 API (reported by `/health`). The native functions `prefix_sample_nano` and `step_sample_nano` sample on the GPU without extra VRAM. Rebuild the native library when upgrading, including any custom `NANO_LIB`. The example above uses greedy decoding. To sample, set a positive `temperature` in the same chat request.

| Request field | Default | Behavior |
|---|---|---|
| `temperature` | `0` | Zero selects greedy decoding. Positive values enable sampling. |
| `top_p` | `1.0` | Keep cumulative probability mass in (0, 1]. |
| `top_k` | `0` | Zero disables the cutoff. A positive integer limits candidates. |
| `repetition_penalty` | `1.0` | Values above 1 penalize tokens from the last 128 generated tokens. |
| `seed` | `null` | Supply an integer to repeat a sampling run. Omit it for a fresh seed at positive temperature. |

- **AnswerBudget** caps `reasoning_budget_tokens` to leave space for the final answer within the output limit. Nano's `answer_reserve` reserves 4,096 tokens at limits of 32,768 or more.
- `RepeatTokenGuard` catches repeated tokens. `PhraseLoopGuard` can close private reasoning early once to recover from a loop. `StopSequenceFilter` suppresses stop strings even across streamed chunks.
- The cross-turn tool-loop guard checks recent tool calls since the last user message. When it detects a loop, it suppresses the repeated calls and returns `finish_reason: "stop"`.
- The v1.9+ response fields include `effective_settings` for reasoning and sampling and `timings` for performance. Set `"stream_options":{"include_usage":true}` to receive timings in the final usage chunk during streaming.

### Separate reasoning for Hermes

Set `display.show_reasoning: true` in Hermes. To receive the model's optional reasoning segment, add these fields to the chat request on the loopback endpoint.

```json
{"include_reasoning": true, "reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": true}}
```

A local Hermes proxy can set the upstream header `X-QALT-Include-Reasoning: 1` instead. The request field takes precedence. The server returns the segment as `message.reasoning_content` or streams `delta.reasoning_content`. Content, JSON and tool arguments stay separate. Missing or empty segments produce no field. The default response omits the segment and still counts reasoning tokens. Set `include_reasoning: false` to hide the field or `enable_thinking: false` to set the reasoning budget to zero.

For **Hermes**, use the custom OpenAI-compatible provider with base URL `http://127.0.0.1:18196/v1` and model `mistral-5-nano-uncensored`. A one-off check from a directory containing a harmless `ticket.txt` is enough to test a real read-only tool.

```bash
hermes chat --oneshot -Q -t file --provider custom \
  --base-url http://127.0.0.1:18196/v1 --api-key local \
  --model mistral-5-nano-uncensored -q 'Read ticket.txt with read_file and return only its contents.'
```

For a custom agent, send OpenAI function definitions in `tools` with `tool_choice` set to `auto` or `none`. Only act on complete calls with `finish_reason` equal to `tool_calls`. Validate the arguments and authorize each action in the client. Append the assistant message, then one `role: tool` message per call, in order, with the matching `tool_call_id` and text result. Submit that history to continue. The client runs tools. The public Nano server accepts text only and exposes Chat Completions. The Windows Anthropic API and host-specific worker scheduler are separate.

### Sharing GPU memory

Between requests, Python callers can move expert weights from GPU 1 into host RAM with `Engine.lend(mib)`. The argument is a **free memory target** in MiB. Restore with `lend(0)`. The HTTP control is disabled by default. To enable it, set a private `QALT_VRAM_KEY` before starting on the default loopback host. Keep the key separate from the chat client.

```python
import json, os, urllib.request

def reserve(mib):
    req = urllib.request.Request(
        "http://127.0.0.1:18196/v1/vram",
        data=json.dumps({"reserve_mib": mib}).encode(),
        headers={"Authorization": "Bearer " + os.environ["QALT_VRAM_KEY"],
                 "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as response:
        return json.load(response)

try:
    print(reserve(18000))
    # Run the other GPU workload here and wait for it to release memory.
finally:
    print(reserve(0))
```

The endpoint accepts 0–18,000 MiB. Keep system RAM available and expect slower responses while weights are on the host. Check that `lent` returns to zero after restoring. A separate image generator must manage its own work and release the GPU first.

### Inference options

- MTP is on by default. Use `--no-mtp` for the target alone or `--dflash2 --draft-width 3` for DFlash-2. Allowed widths are 1 (default), 3 and 7. DFlash-2 disables prefix caching.
- Use `--exact-prefill` to disable fast tensor prefill. In MTP and plain modes, send `"prefix_cache": false` to disable prefix reuse for a request.

Explicit paths take precedence over environment variables. Defaults below are relative to the working directory for GGUF files and the module directory for the library and drafter.

| Engine argument | Environment | Default |
|---|---|---|
| `model_path` | `NANO_MODEL_PATH` | `NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS.gguf` |
| `mtp_path` | `NANO_MTP_PATH` | `mtp.gguf` |
| `lib_path` | `NANO_LIB` | `nano/libnano.so` |
| `dflash_path` | `NANO_DFLASH_PATH` | `nano/tensor/model.safetensors` |

## Unit tests and benchmarks

See the [matched llama.cpp comparison](../docs/NANO_COMPARE.md) for raw measurements and the optional throughput regression check.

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
