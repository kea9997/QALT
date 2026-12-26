<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>

# QALT

[![QALT · Glimmer 30B on RTX 5090 Laptop or RTX 3090 · Nano 95B on dual RTX 3090](docs/assets/banner.svg)](https://kea9997.github.io/QALT/)

[![Glimmer](https://github.com/kea9997/QALT/actions/workflows/glimmer.yml/badge.svg?branch=main)](https://github.com/kea9997/QALT/actions/workflows/glimmer.yml) [![Nano API](https://github.com/kea9997/QALT/actions/workflows/nano.yml/badge.svg?branch=main)](https://github.com/kea9997/QALT/actions/workflows/nano.yml) [![License MIT](https://img.shields.io/badge/License-MIT-c01962?labelColor=21142f)](LICENSE) [![QALT v1.12.0](https://img.shields.io/badge/release-v1.12.0-006979?labelColor=21142f)](https://github.com/kea9997/QALT/releases/tag/v1.12.0)

With **QALT v1.12.0**, a single RTX 3090 (Linux, SM86 INT4) achieved **full speed and feature parity** with the RTX 5090 Laptop (Windows, SM120 NVFP4) in our Glimmer tests. **SM86 INT8 Tensor Core prefill** reached **2,899.8 tok/s at 4K (+62.4%)** and **2,779.6 tok/s at 16K (+60.2%)**.

[Website](https://kea9997.github.io/QALT/) · [3090 vs 5090 Laptop](#rtx-3090-vs-rtx-5090-laptop) · [Truth 200 #1 (#68)](https://github.com/yunjingyu/TruthBenchmark-Results/issues/68) · [Nano 256K results](docs/NANO_256K.md) · [Hardware guide](#what-runs-on-your-hardware) · [Benchmarks](#benchmarks) · [Connect agents](#connect-agents--tools) · [v1.12.0 release notes](https://github.com/kea9997/QALT/releases/tag/v1.12.0)

## Hardware Support Matrix

| GPU | Platform | Model | Context | Setup |
|---|---|---|---|---|
| RTX 5090 Laptop · 24 GB | Windows · SM120 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | 262K | [Windows quick start](#2-command-windows-quick-start) |
| Single RTX 3090 · 24 GB | Linux · SM86 | Muse Glimmer 1.5 30B INT4 QAT + DFlash-2 | 262K | [Linux quick start](#linux-single-gpu-rtx-3090-quick-start) |
| Dual RTX 3090 · 48 GB (2 × 24 GB) | Linux · SM86 | Mistral Nano 95B IQ3_XXS + MTP · GPU sampling | 256K | [Nano setup](#mistral-nano-95b--256k-on-two-rtx-3090s) |

## Glimmer

### Muse Glimmer 1.5 30B on one RTX 5090 Laptop

On Windows, **Glimmer NVFP4 ranked #1 among 30B models** on [Truth Benchmark 200](https://yunjingyu.github.io/TruthBenchmark-Results/). Warm Sleep wakes in about **1.3 seconds** and retains the `HostPrefix` KV cache. With `--idle 0`, the model stays loaded on AC power until Smart Auto-Unload frees VRAM for a game, another CUDA job or a switch to battery.

**Adaptive drafting** uses `auto` by default. It keeps DFlash-2 active while proposals are useful and measures single-token cost after sustained misses. [Mode selection and low-acceptance results](docs/G16.md#adaptive-drafting)

**[Download Windows source kit (v1.12.0)](https://github.com/kea9997/QALT/releases/download/v1.12.0/QALT-Glimmer-v1.12.0-Windows.zip)** · [Official Leaderboard](https://yunjingyu.github.io/TruthBenchmark-Results/) · [Truth 200 #68 Record](https://github.com/yunjingyu/TruthBenchmark-Results/issues/68) · [Raw Run Gist](https://gist.github.com/kea9997/54f61a9f715088707cef333b1d41fa2d) · [Share a GPU result](https://github.com/kea9997/QALT/issues/new?template=benchmark.md)

| Truth Benchmark 200 (#68) · Single RTX 5090 Laptop 24 GB | Result | Highlights |
|---|---:|---|
| **Overall Score** | **184 / 200 (92.00%)** | **#1 Muse-Glimmer-1.5 (30B)** · `limits=0`, `loops=0` |
| **By Category** | Math **50/50** · IFEval **49/50** | Science **45/50 (90%)** · Coding **40/50 (80%)** |
| **Decode Speed** | **185.74 tok/s** mean | Weighted **169.63 tok/s** · Peak **296.87 tok/s** · `1.58M` tokens (`~266 tok/s` short chat) |
| **Prefill Speed** | **2,400–2,850+ tok/s** | Dense global attention default · 262K context · `131K` max output |
| **On-Demand Local Vision** | **0 MiB** permanent VRAM | 50-layer SM120 ViT · **0%** text decode loss · OpenAI `image_url` compatible |

Measured on one RTX 5090 Laptop (24 GB, SM120, AC power) with `bf16-first`, dense global attention, `T=0.5`, `top_p=0.95`, adaptive DFlash-2 tree (`cal=120`), `max_tokens=98,304`, and `AnswerBudget` 4,096 reserve. Two previously truncated coding problems (`Q84` 95,834 tok, `Q85` 69,931 tok) both passed naturally. Full configuration and reproduction details are in [docs/G16.md](docs/G16.md#glimmer-v190-highlights--truth-benchmark-200-68).

### 2-command Windows Quick Start

Extract the ZIP and run these two commands inside the folder. You need 64-bit Python 3.13 with the Windows `py` launcher, a CUDA 13 compatible driver, and about 25 GB free on disk. Setup checks your GPU and installs dependencies (including `pillow==13.0.0` for local vision) before asking to download the [model pair](docs/G16.md#windows-single-gpu-nvfp4) (~19.3 GB). Run just the last command next time.

```powershell
.\qalt-glimmer-setup.cmd
.\qalt-glimmer.cmd
```

Want to connect **Hermes, Cline, Cursor, Open WebUI, or DeepSeek Harness**? Launch the OpenAI-compatible API + EN/KO dashboard in one command (use `--idle 0` on AC power to keep it loaded with Warm Sleep + Smart Auto-Unload):

```powershell
$env:QALT_API_KEY = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
.\.venv\Scripts\python.exe -X utf8 -m glimmer.local_api --port 18090 --idle 0 --dashboard-port 8089
```

Endpoint: `http://127.0.0.1:18090/v1` · Model ID: `muse-glimmer-1.5-30b-nvfp4` · Dashboard: `http://127.0.0.1:8089/` (supports text, SSE streaming, tool calls, and OpenAI `image_url` vision payloads).

#### Optional: Korean DFlash-2 Drafter (`KO-DFlash2`, +20.9% Korean prose, lossless)

Convert the Apache-2.0 Korean-distilled 5-block drafter patch from [`bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch`](https://huggingface.co/bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch) in one command (SHA256-verified against all 83 tensors; keeps the stock assistant untouched):

```powershell
.\.venv\Scripts\python.exe -m glimmer.apply_ko_dflash2
.\qalt-glimmer.cmd --assistant ko --chat
# Or for the local API (always-loaded on AC + Warm Sleep + Smart Auto-Unload):
.\.venv\Scripts\python.exe -X utf8 -m glimmer.local_api --port 18090 --idle 0 --assistant ko --dashboard-port 8089
```

Set `QALT_ASSISTANT=ko` to make it your default (pass `--assistant stock` or unset to revert). Verified on RTX 5090 Laptop (`ABBA`, greedy `T=0`, **100% exact token match**): Korean prose **`+20.89%`** (`78.59 → 95.00 tok/s`, story `+36.09%`), Korean practical **`+9.50%`**, English coding **`+1.50%`**, English reasoning `-0.46%`. See [docs/G16.md](docs/G16.md#optional-korean-drafter-ko-dflash2).

Try a short first turn with `.\qalt-glimmer.cmd --chat --effort low --limit 256`. The launcher defaults to `xhigh` and up to 8,192 output tokens. To upgrade, stop the shared server, extract into a fresh folder, and reuse your existing `models` directory.

<details>
<summary>Previous v1.8.0 100-prompt concise-mode regression check</summary>

| RTX 5090 Laptop 24 GB · 100 requests | Pooled decode | Total time | Natural stops | Exact checks |
|---|---:|---:|---:|---:|
| Previous concise instructions | 165.56 tok/s | 119.83 s | 95/100 | 19/19 |
| v1.8.0 concise instructions | **169.09 tok/s** | **116.06 s** | **100/100** | **19/19** |

One interleaved December 23 run used the same decoder, user text and 192 or 256 token caps. System instructions changed for nine requests. The other 91 produced identical token IDs. Output fell from 12,203 to 11,817 tokens. The 2.1% improvement includes the change in response mix. Natural stops do not measure correctness.

</details>

[Compare the 100 prompts](https://kea9997.github.io/QALT/?suite=v180#results) · [Cumulative CSV](docs/glimmer-v180.csv) · [Method and reproduction](docs/G16.md#glimmer-v180-results) · [v1.7.0 results](docs/G16.md#glimmer-v170-results) · [Earlier Basalt comparison](docs/G16.md#streaming-nvfp4-mlp-weights)

### Linux Single-GPU RTX 3090 Quick Start

Serve Glimmer INT4 QAT with stock INT4 DFlash-2 at **262K** on one RTX 3090. The measured footprint was **20.9–21.6 GiB**. Both Meta’s stock INT4 and `electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored` are supported.

Follow the [Linux prerequisites](glimmer/README.md#build-and-run), set `MODEL` and `ASSISTANT` to the two local weight directories, then run from the repository root.

```bash
export QALT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash glimmer/build.sh
python -m glimmer.local_api --backend int4 --device 0 --ctx 262144 --port 18090 --dashboard-port 8089 --idle 0 --smart-unload \
  --model "$MODEL" --assistant "$ASSISTANT"
```

Use `http://127.0.0.1:18090/v1` with model `muse-glimmer-1.5-30b-int4` and the generated key. Open the dashboard at `http://127.0.0.1:8089/`.

With FP16 GPU sampling and CUDA graph replay (`T=0.5`, `top_p=0.95`, `top_k=64`), math reasoning (`effort=high`) reached **247–252 tok/s**, Python coding **211.8 tok/s** (5.04× the 42.0 tok/s baseline without DFlash-2), and Korean SSE streaming **144–150 tok/s**. Fixed seeds reproduced the same tokens in 100% of tested runs. [Serving options and measurements](glimmer/README.md#single-gpu-api)

#### Glimmer feature parity on a single RTX 3090

Both GPUs support 262K context, GPU sampling, generation guards and the dashboard. On a two-card host, use `--device 1` to run Glimmer on one RTX 3090 and leave GPU 0 entirely free.

- **On-demand local vision** uses a 50-layer BF16 ViT (`glimmer/vision_sm86.py`) that streams 1,309 tensors from `model-00004-of-00004.safetensors` only when needed. Send a base64 data URL in an OpenAI `image_url` part. Image encoding and the answer took **1.06 s** end to end (305.3 tok/s decode), with **0.0 MiB** of permanent vision VRAM.
- **Warm Sleep and persistent `HostPrefix`** (`glimmer/sm86_warm.py`) reduced VRAM use from **20,784 to 764 MiB** during sleep. Wake from host RAM took **1.44 s**. Restoring the KV cache for **1,990/2,006** tokens took **19.5 ms** with a 4 GiB LRU budget.
- **`KO-DFlash2`** increased Korean prose speed by **8.8%** (125.19 → 136.22 tok/s). The output matched the stock assistant token for token (**768/768**, 100% lossless).

To try the Korean drafter, stop the stock server and keep `MODEL` and `QALT_API_KEY` set. The first command converts the 83-tensor Apache-2.0 patch to SM86 fractional INT4. The second starts the API with the converted assistant.

```bash
python -m glimmer.apply_ko_dflash2 --format int4
python -m glimmer.local_api --backend int4 --device 0 --ctx 262144 --model "$MODEL" \
  --assistant ko --port 18090 --dashboard-port 8089 --warm-sleep --host-prefix-mib 4096
```

The converter looks for `~/.local/share/muse-glimmer-15/models/INT4-assistant` first, then `models/INT4-assistant`. For a custom location, add `--stock-dir "$ASSISTANT" --out-dir "$PWD/ko-int4"` to the conversion command and replace `--assistant ko` with `--assistant "$PWD/ko-int4"`.

#### RTX 3090 vs RTX 5090 Laptop

We ran Muse Glimmer 1.5 30B INT4 QAT with `KO-DFlash2` (`--assistant ko`) on one 24 GB RTX 3090. Here’s how **SM86 INT8 Tensor Core prefill** changed throughput on that card.

| Input | Before (tok/s) | INT8 (tok/s) | Speedup |
|---|---:|---:|---:|
| 4K | 1,785.5 | **2,899.8** | **+62.4%** |
| 16K | 1,735.6 | **2,779.6** | **+60.2%** |

The RTX 3090 reached the high end of the RTX 5090 Laptop’s 4K range (2,400–2,850+ tok/s) and matched its speed at 16K. The default `QALT_SM86_INT8_PREFILL=all` keeps attention in layers `0..3` in exact FP16, following G16’s `bf16-first` approach. Before starting the server, set `QALT_SM86_INT8_PREFILL=mlp` to use INT8 only for the MLP or `QALT_SM86_INT8_PREFILL=0` to disable INT8 prefill.

Both GPUs ran the same prompts. **Pooled decode** is the total generated tokens divided by total decode time (tok/s).

| Workload | RTX 3090 · SM86 INT4 QAT | RTX 5090 Laptop · SM120 NVFP4 | RTX 3090 relative to Laptop |
|---|---:|---:|---:|
| `fresh100` · 100 prompts · `low`, `T=0` | **189.20** | 169.09 | **+11.9%** |
| `fresh100` · exact checks | **19/19** | **19/19** | 100% on both |
| [v1.9.2](docs/G16.md#v192-measurements) · 6 cases · `auto` | **198.89** | 204.59 | 97.2% |
| [v1.9.2](docs/G16.md#v192-measurements) · 6 cases · `off` | **49.17** | 41.32 | +19.0% |

On the RTX 3090, **98/100** `fresh100` prompts stopped naturally. Total runtime fell from **199.92 s to 149.88 s**, saving 50.0 s. Peak readings were 62°C, 68% fan speed and 299 W. In the six-case `auto` run, `tool` reached **393.4 tok/s** and `ko_think` reached **218.8 tok/s**.

## Mistral Nano 95B · 256K on two RTX 3090s

**[Truth Benchmark 200 #80](https://github.com/yunjingyu/TruthBenchmark-Results/issues/80) · 181/200 (90.5%)** with IQ3_XXS + MTP. Nano scored **42/50 Coding**, 48/50 Math, 44/50 Science and 47/50 IFEval at **132.4 tok/s weighted** (134.6 tok/s mean). `limits=0`, `loops=0`, `flags: []`.

QALT v1.12.0 ships the Nano v1.9.0 API with [GPU sampling](nano/README.md#gpu-sampling-and-guards) at no extra VRAM cost. Nano reuses the 4,096-row draft probe, reserves tokens for the answer and guards against repetition and tool loops. Responses include `timings` and `effective_settings`.

In a separate [256K test](docs/NANO_256K.md), Nano averaged **195.4 tok/s** across 12 completed requests. The fastest request generated CSV at **219.3 tok/s**.

| 256K profile · CUDA source | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| 4,096 tokens | 4,057.2 | 183.2 |
| 16,384 tokens | **4,159.0** | **169.2** |
| 262,016 tokens | 2,620.0 | 125.4 |

The table uses separate code prompts, zero prefix reuse and 128 forced output tokens. Input and output share 262,144 positions. [Per-request results and raw data](docs/NANO_256K.md) · [Interactive charts](https://kea9997.github.io/QALT/?suite=256k#results)

### Start on your hardware

| What do you want to run? | Tested setup | Start here |
|---|---|---|
| **Mistral Nano 95B** with MTP · 128K or 256K | Linux · 2 × RTX 3090 24 GB | [Nano setup](nano/README.md#build-and-run) |
| **Muse Glimmer 1.5 30B NVFP4** with DFlash-2 · 262K | Windows · RTX 5090 Laptop 24 GB | [Run locally](docs/G16.md#windows-single-gpu-nvfp4) · [Basalt comparison](docs/G16.md#streaming-nvfp4-mlp-weights) |
| **Muse Glimmer 1.5 30B INT4 QAT** with DFlash-2 · 262K | Linux · RTX 3090 24 GB | [Single-GPU API](glimmer/README.md#single-gpu-api) |
| **DeepSeek V4.1 Flash or Qwen3.8 Flash-Next** with a local chat UI and agent APIs | Windows · RTX 5090 Laptop 24 GB · 64 GB RAM · 2 NVMe drives | [Windows setup](#quick-start) |
| **DeepSeek V4.1 Flash 1214** on two GPUs | Linux · 2 × RTX 3090 24 GB · 128 GB RAM | [DeepSeek setup](docs/LINUX_MULTIGPU.md#install-or-update) |

**Run the measured profile from `main`.** [Download the two GGUF files and prepare the MTP head](nano/README.md#reproduce-the-benchmark-model), then run `QALT_NANO_CONTEXT=262144 bash nano/start.sh`. The plain launcher defaults to 128K. [256K memory requirements](nano/README.md#optional-256k-window-on-two-rtx-3090s)

Tried another setup? [Share a reproducible result](https://github.com/kea9997/QALT/issues/new?template=benchmark.md) so others can compare their hardware.

## Why QALT

- **Read long code prompts.** QALT batches MoE experts for prefill. During generation, its multi-token prediction (MTP) head proposes tokens that the full model verifies. [How the 256K build works](nano/README.md#optional-256k-window-on-two-rtx-3090s)
- **Use your existing agent client.** The Windows server streams responses and supports parallel tool calls through OpenAI and Anthropic APIs. The Linux Nano server supports [OpenAI-compatible streaming and function calls](nano/README.md#streaming-and-tools), tested with Hermes.
- **Share the GPU with other apps.** The Windows tray frees VRAM when the model goes idle and reloads it on the next API request. On Linux, Nano’s [Python API](nano/README.md#build-and-run) can move some expert weights into RAM between requests and restore them later.
- **Run models larger than VRAM.** QALT keeps frequently used experts in GPU and system memory. It reads the rest from NVMe while the GPU computes. In the [Qwen benchmark](#same-engine-two-more-model-families), all experts fit in memory, so inference needed **zero SSD reads for expert weights**.

### Nano v1.4.0 in action

This earlier recording shows a Python request through the local streaming API.

![Real Nano response replay showing a Python function and two checks](docs/assets/nano.gif)

Recorded stream replayed at 0.25× speed. Both generated assertions passed. [Download MP4](https://github.com/kea9997/QALT/releases/download/v1.4.0/QALT-Nano-demo.mp4)

<details>
<summary>How the Windows engine handles memory, decoding and tool calls</summary>

In an earlier Fast benchmark, **44.5%** of DeepSeek’s experts fit in VRAM and pinned RAM. On the Korean workload, **97.4%** of expert requests hit VRAM because the router repeatedly selected the same experts.

```mermaid
flowchart LR
    R[Request] --> A[Dual API / Web UI] --> E[Rust / CUDA engine]
    E <--> S[3-Tap MTP / Prompt Lookup]
    subgraph T[3-Tier Expert Storage]
        V[Hot VRAM cache] <--> P[Pinned RAM] <--> N[Parallel N-NVMe]
    end
    E <--> V
```

- **Three memory tiers.** A CUDA, C++17 and Rust core overlaps striped NVMe reads with execution and promotes frequently used experts into VRAM. The server and tray use `numpy`, `regex` and `jinja2`. Inference runs without PyTorch.
- **Speculative decoding.** A 168.5 MB three-tap draft head (`eagle_1214.bin`) predicts candidate tokens. Prompt lookup finds continuations already in the input. The target model verifies both.
- **Native low-bit kernels.** The Q3_K Engram decoder reads the original shard directly. IQ2_XXS and IQ3_XXS MoE kernels use Q8_1 and `__dp4a`. Tensor Cores accelerate prefill. FP8, NVFP4 and INT8 KV formats help fit 64K contexts, depending on architecture.
- **Three architectures in one binary.** `deepseek41` (DeepSeek-V4.1-Flash-1214 / 1017), `qwen_moe` (Qwen3.8-Flash-Next), `generic_gguf` (Llama, Qwen2, Qwen3, Qwen3.5 Hybrid, Qwen3-MoE, Qwen4-MoE).
- **Two native APIs.** OpenAI `/v1/chat/completions` and Anthropic `/v1/messages` support streaming and parallel tool calls. The client executes the tools.
- **Windows tray and [EN/KO dashboard](http://127.0.0.1:8089/).** Watch live VRAM, RAM and NVMe activity. The animated HUD shows the last completed turn’s MTP acceptance and expert hit rate. A new request wakes the sleeping model.

</details>

## Benchmarks

### Mistral Nano · Linux dual RTX 3090

**256K · IQ3_XXS + MTP · Linux · 300 W per GPU** · [Build `8eb65f7`](https://github.com/kea9997/QALT/commit/8eb65f7c4b75c6eb7d8657aeeb0ae17ded9b7d4c)

- Mean decode rose from 191.8 to **195.4 tok/s** (+1.9%). All 12 completed responses matched the previous build token for token. Pooling tokens and time gives **193.0 tok/s**.
- At 16K input, prefill rose 0.8% and decode changed by −0.3%. At full capacity, prefill was **5.7% lower** than the previous session.
- Through Hermes, Nano found a code in 261,632 input tokens with 512 reserved for output. The request took **83.26 s** at 3,164.7 tok/s prefill and 129.3 tok/s decode.

[All 12 tasks and five input lengths](docs/NANO_256K.md) · [Earlier 128K engine comparison](docs/NANO_COMPARE.md)

#### Earlier 128K task suite

**NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS** · [`nano/` native CUDA backend](nano/README.md) · Wave 4 · `sm_86` · 128K context + MTP

| Case | Prefill PP (tok/s) | Decode TG (tok/s) |
|---|---:|---:|
| `short_48` | 712.3 | 124.0 |
| `ctx_512` | 2,121.9 | 139.2 |
| `code_16k` | 3,244.6 | 127.5 |
| `needle_32k` | 3,669.6 | 122.3 |
| `needle_128k` | 3,299.5 | 132.1 |
| `code_128k` | 2,798.7 | 150.1 |

The `code_128k` task asks Nano to find a constant in CUDA source. Reading 130,944 input tokens took 46.8 seconds. The model generated 34 tokens. Decode speed measures only the interval after the first output token.

In a separate live server test, Nano retrieved `L42-703` from a 130,944-token prompt at 3,311.4 tok/s prefill and 136.5 tok/s decode. It passed 8/8 Python coding tasks.

### Windows benchmarks

**ROG Zephyrus G16** · RTX 5090 Laptop 24 GB (`sm_120`) · Intel Core Ultra 9 285H · 64 GB DDR5 · Dual NVMe · 64K context

Decode excludes the first token. TTFT measures time to first token. Each row reports selected runs. Prompt content, routing policy and cache state matter.

#### DeepSeek-V4.1-Flash-1214

`IQ2_XXS-Engram-Q3_K` · full prefill · 65,536-token context

In [QALT v1.2.0 for Windows](https://github.com/kea9997/QALT/releases/tag/v1.2.0), Exact keeps all six selected experts. Adaptive uses two to six during generation. Across 14 requests with reasoning enabled, Adaptive reduced mean completion time from 19.99 to **14.14 seconds**.

| Workload | Exact (default) | Adaptive (opt-in) |
|---|---:|---:|
| Reasoning on · 14 requests pooled | 15.39 tok/s | 19.07 tok/s |
| Reasoning on · interval merge code | 14.83 tok/s | 23.22 tok/s |
| Mean time to first visible answer | 18.16 s | 12.17 s |
| Mean time to completion | 19.99 s | 14.14 s |
| Reasoning on · correct answer and format | 10/10 | 10/10 |
| Reasoning off · correct answer and format | 7/10 | 6/10 |
| Reasoning off · 512-token code | 13.00 tok/s | 26.73 tok/s |
| Reasoning off · four 512-token tasks pooled | 18.28 tok/s | 35.56 tok/s |

Both modes completed all 14 requests. Output lengths and cache states differed, and only ten questions were scored. A separate Adaptive request for an LRU cache and tests used the entire 8,192-token allowance on reasoning and returned no answer. Prefer Exact for longer code and accuracy-sensitive work.

The 512-token runs measure generation speed only. Excluding number sequences brings Adaptive to 31.01 tok/s. [Protocol and reproduction commands](docs/BENCHMARKS.md#deepseek-1214-v120)

#### Historical measurements

These results used earlier configurations. Perplexity and greedy parity apply to Exact.

| Other measurements | Result | Conditions |
|---|---:|---|
| 4K / 8K prefill | **682.5 / 662.4 tok/s** | Speculation off |
| 4K / 8K prefill | 600.2 / 579.8 tok/s | Lookup + 1214 EAGLE |
| Numbers | **48.48 tok/s** | Lookup only, separate cache configuration |
| Anthropic parallel tools | **30.45 tok/s** | 464.2 tok/s prefill · 0.73s TTFT |
| Expert residency | **44.5%** | (1,839 VRAM + 4,997 RAM) / 15,360 |
| Held-out perplexity | **3.1491** | `exact` |
| Greedy parity | **PASS** | `exact` |

We withdrew the earlier math headline and its pooled result after finding a repeated, incorrect response. [Measurement correction](docs/BENCHMARKS.md#historical-correction)

#### Same engine, two more model families

| Workload | Qwen3.8-Flash-Next | Generic GGUF · DeepSeek-V4.1-Distill-Qwen-9B |
|---|---:|---:|
| Format | IQ3_XXS · 70.91 GB | Q4_K_M · 5.38 GB |
| 1K prefill | — | 2,662.6 tok/s |
| 4K prefill | **1,943.3 tok/s** | **2,557.2 tok/s** |
| 7.85K prefill | 1,904.0 tok/s | — |
| Numbers | 118.5–122.0 tok/s | — |
| Math | 101.4 tok/s | — |
| Code decode | 89.0 tok/s | 80.5–80.6 tok/s |
| Sustained 2.5K | 82.4 tok/s | — |
| Korean | 65.8 tok/s | — |
| Warm PPL | 3.966–4.000 | — |
| Memory | 100% of experts in VRAM + RAM · 0 B SSD expert reads | 7,210 MiB VRAM · 64K INT8 KV |

The GB labels above use binary units (GiB) for model sizes. Qwen ran with `fast`, `vram-only`, native MTP and lookup. SSD reads here count expert fetches during inference. [Earlier measurements](docs/BENCHMARKS.md) cover other configurations.

## What runs on your hardware?

Sizing guidance for Windows x64. Only the last row describes the benchmark laptop.

| VRAM | RAM | NVMe | Starting point |
|---:|---:|---|---|
| 16 GB | 32 GB | Single | Try a small single-file GGUF. Reduce context if KV memory is tight. |
| 16 GB | 64 GB | Dual | Try MoE offload with smaller GPU cache limits. Expect SSD reads. |
| 24 GB | 32 GB | Single | Start with the 9B GGUF. Lower `ram_mib` before trying Qwen MoE. |
| 24 GB | 64 GB | Dual | DeepSeek 1214 with striped experts or Qwen3.8 with resident experts. |

## Quick start

These steps cover Windows. On Linux with two RTX 3090s, follow the [Mistral Nano](nano/README.md#build-and-run) or [DeepSeek 1214](docs/LINUX_MULTIGPU.md#install-or-update) guide. Download model weights separately.

### 1. Clone and build

Open **x64 Developer PowerShell for Visual Studio** with Git, MSVC C++17, CUDA 13 with cuBLAS (`CUDA_PATH`), Rust (`rustc`) and Python 3.12. Python 3.10 is the runtime minimum. Use 3.11+ for packing and draft verification. The Windows build uses CMake with Ninja when available and otherwise calls the compilers directly.

```powershell
git clone https://github.com/kea9997/QALT.git
cd QALT
.\setup.ps1 -Build
```

Setup creates `.venv`, installs the [three runtime packages](requirements.txt), copies [the example](qalt.example.json) only if `qalt.json` is absent and builds for `sm_86`, `sm_89` and `sm_120`. With existing binaries, omit `-Build`. For a specific interpreter use `-Python`. Use `-SkipVenv` to install into that interpreter directly.

#### DeepSeek 1214 acceleration

For a fresh Windows installation, run `.\setup.ps1 -Build -DeepSeek1214` in place of the build command above. It selects 1214 in a new configuration and preserves any existing `qalt.json`. Obtain the GGUF separately in step B.

For an existing checkout, run these commands from the repository root with Python 3.11+ to install the [acceleration package](https://github.com/kea9997/QALT/releases/tag/assets-1214-v1.0.0). On Linux, follow the [dual RTX 3090 setup](docs/LINUX_MULTIGPU.md) for model preparation and inference.

```sh
python src/install_1214.py
python src/install_1214.py --verify
```

The installer checks the pinned SHA256 of the 140 MB ZIP and each of the four files. Allow 320 MB free for installation. For offline installation, append `--archive <path-to-zip>` to the first command. `--verify` checks local files without downloading. A conflicting file stops installation. Use a separate checkout to keep custom weights.

#### Upgrading to v1.2.0

Exit the QALT server and tray, preserve local changes and use a developer PowerShell. Rebuild the native DLL for the updated runtime. Your existing `qalt.json` and model files stay in place.

```powershell
git pull --ff-only
.\build.cmd --universal
.\qalt.cmd doctor
```

### 2. Check the environment and choose a model

```powershell
.\qalt.cmd doctor
```

Doctor also runs before setup with `python src\doctor.py`. Missing weights are expected on a fresh clone. Choose **A or B** below. In `qalt.json`, set `default_model` at the top level, alongside `models`. Paths resolve from the repository root. You can remove unused examples.

**A · 60-second GGUF check with a file you already have**

Set `"default_model": "local-gguf"`. Under `models` → `local-gguf`, replace `shards` with a one-element list such as `["models/my-model.gguf"]` or an absolute path in the same list. Match `quant` to the file. The sample uses `Q4_K_M` and INT8 KV. Use a supported layout with a compatible tokenizer and tensor types. Download and load time depend on the model.

**B · DeepSeek-V4.1-Flash-1214 on dual NVMe**

Download the seven `IQ2_XXS-Engram-Q3_K` shards from [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) with the optional `hf` CLI or manually. Reserve space for the download and packed weights. Enter a fresh directory on the other NVMe for stripe A. Stripe B and the core stay under `models/ds1214`.

```powershell
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir downloads/ds1214
$a = Read-Host "Stripe A folder on second NVMe"
.\.venv\Scripts\python.exe src/qalt_pack.py pack-deepseek --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K --out-a "$a" --out-b models/ds1214 --ratio 61:39
```

Set `"default_model": "deepseek-v4.1-flash-1214-iq2-xxs"`. Keep the original Engram shard in place. The pack manifest records its path and both stripes. For prompt lookup alone, set `"eagle_path": null`. For existing setups, compare the 1214 entry with [the example](qalt.example.json). `eagle_path=eagle/eagle_1214.bin`, `expert_rank=models/hot_experts_general.bin`, `prompt_lookup=true`, `spec_max=7`, `mtp_max=1`, `spec_min_p=0.85`.

### 3. Launch and open the dashboard

```powershell
.\qalt.cmd doctor --strict
.\qalt-tray.cmd
Start-Process http://127.0.0.1:8089/
```

**For B without `models/hot_experts_general.bin`, replace the tray command with `.\qalt-server.cmd --no-prewarm-ram`** and open [the dashboard](http://127.0.0.1:8089/) in your browser. For a foreground server with the default settings, run `.\qalt-server.cmd`. Run one launcher at a time.

The tray starts in standby. Click the pink Q and send a message. The first request waits for the model to load. Idle unload defaults to 20 minutes. Keep the unauthenticated API on loopback. Automatic KV snapshots in `cache/kv_snapshots/` can contain recoverable prompt text. Use `.\qalt-server.cmd --no-auto-snapshot` to disable automatic saves.

For DeepSeek 1214, choose **Preset → Adaptive** or run `.\qalt-adaptive.cmd` in place of the tray. The dedicated launcher uses port 8096 for the [dashboard](http://127.0.0.1:8096/) and API (`http://127.0.0.1:8096/v1`). Switching presets in the dashboard keeps the current port. Adaptive lets the model end its own reasoning. Total output and context limits still apply.

## Connect agents & tools

Use the active ID from `GET /v1/models`. Examples use `local-gguf`. In Cline, Cursor or Open WebUI, choose the OpenAI-compatible provider and enter `http://127.0.0.1:8089/v1` if the client can reach the host loopback interface. Keys below are placeholders.

**curl · OpenAI / Anthropic (Bash)**

```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
curl http://127.0.0.1:8089/v1/messages -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' -H 'x-api-key: local' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
```

**Claude Code · PowerShell**

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8089"
$env:ANTHROPIC_API_KEY = "local"
$env:ANTHROPIC_MODEL = "local-gguf"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "65536"
claude
```

**Python · OpenAI SDK** (`python -m pip install openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
reply = client.chat.completions.create(
    model="local-gguf", max_tokens=128,
    messages=[{"role": "user", "content": "Explain KV caching."}],
)
print(reply.choices[0].message.content)
```

**Hermes Agent** · Merge this provider into `config.yaml` and select `custom:local-qalt`.

```yaml
providers:
  local-qalt:
    base_url: http://127.0.0.1:8089/v1
    api_mode: chat_completions
    api_key: local-only
    default_model: local-gguf
    context_length: 65536
    models:
      local-gguf:
        context_length: 65536
```

## Advanced settings

<details>
<summary>Pack models and tune storage</summary>

Run `.\qalt.cmd probe --drives X:,Y:` with your drive letters to measure reads. For [pack_deepseek](src/pack_deepseek.py), `--shards` takes a directory, `--out-a` and `--out-b` select destinations, and `--ratio` takes two positive percentages totaling 100. Resume an interrupted pack with identical arguments. A completed pack has `model.json`.

Qwen3.8 reads both GGUF shards in order. Set `mtp_dir` to the matching draft directory. Start with the sample’s `balanced` and `cap16` settings. Check residency in `/api/status` before trying `fast` with `vram-only`.

</details>

<details>
<summary>Train an MTP draft head</summary>

Install [training dependencies](eagle/requirements.txt) in a separate environment with `python -m pip install -r eagle/requirements.txt`. The [EAGLE guide](eagle/README.md) documents the 1017 experiment. For 1214, keep `eagle_1214.bin`, `shortlist_1214.i32` and `training_1214.json` together in `eagle/`. Use a matching head for each checkpoint.

</details>

<details>
<summary>Routing presets</summary>

- `exact` is the default. It keeps all selected experts for lossless routing on factual and multilingual tasks. Use temperature 0 for greedy parity checks.
- `adaptive` is an optional DeepSeek 1214 mode. It keeps all six experts for prefill and through the verification window covering the first 64 reasoning tokens, or the first eight generated tokens when reasoning is disabled. It then uses Turbo's cache and weight rules to select two to six experts. Repeated reasoning restores all six for at least 64 more tokens at a verification boundary. When the model naturally ends reasoning, it restores all six through the window covering the first 48 answer tokens. Outputs can differ from Exact.
- `balanced` prunes routes conservatively to reduce transfers.
- `fast` favors cached experts. Check quality on your own prompts before switching.
- `turbo` is an experimental DeepSeek server preset. Auto prefill uses Balanced routing for up to 128 new prompt tokens. Generation uses Balanced until the first verification boundary at or after 24 output tokens. Turbo then retains GPU hits and experts with at least 26% of the routing weight. It favors staged experts and restores the strongest remaining routes as needed to cover at least 50% with at least two experts. This approximation may change the answer. Use Exact for accuracy-sensitive work.

Turbo adjusts draft length based on recent matches. With prompt lookup enabled, it can also extrapolate regular numeric columns at both zero and nonzero temperatures. The target model verifies proposals. After a loop penalty clears, Turbo resumes speculative verification.

For accuracy-sensitive chat, start `.\qalt-server.cmd --preset exact`. DeepSeek 1214 keeps all six routed experts in prefill and generation. During reasoning, Exact suppresses the loop guard and never injects an end-of-thinking marker. EOS, request stops, output and context limits still apply.

Start Adaptive with `.\qalt-adaptive.cmd` on `http://127.0.0.1:8096/v1`. Avoid loading a second copy on the same GPU. During reasoning, Adaptive uses repetition signals to restore all six experts. It does not accept a separate thinking limit. Request stops, output limits and context limits still apply.

For measurements, use `.\qalt-adaptive.cmd --no-auto-snapshot --snapshot-namespace bench36` and `python tests/deepseek_bench.py --port 8096 --suite adaptive --tokens 512`. Use `adaptive-chat`, `adaptive-quality` and `adaptive-code` for reasoning-enabled chat, ten scored questions and a full LRU implementation with tests. These suites clear KV. With `QALT_IO_STATS=1`, `expert_io.experts_per_layer` averages active experts per layer across verified rows including rejected drafts.

DeepSeek Exact uses the higher of the configured EAGLE confidence threshold and 0.98. When prompt lookup is enabled, it adjusts suffix draft length to recent matches and proposes continuations of regular numeric sequences. The target verifies every proposal and commits only accepted tokens.

On Windows, Exact can retain weights fetched for drafts if the union of experts fits in both tiers. Rejected proposals earn no frequency credit. GPU eviction favours keeping recently used weights and GPU-only copies. Recency carries more weight when fetching an expert from SSD. The first wave of prefill SSD reads overlaps pinned RAM uploads.

After eight consecutive EAGLE probes below the confidence threshold, Exact skips three verification windows between probes until a proposal clears the threshold. Short suffix matches start with a single proposed token. These adjustments preserve target verification, expert count and reasoning termination.

With full cache seeding, up to five early prefill calls check available memory. Missing layers have first claim on the growth budget. Within the configured ceiling, the first extension can add up to 8 GiB and the second up to 4 GiB. Each extension checks for 10 GiB of remaining physical and commit headroom. New slots fill on demand.

Use a dedicated server with `.\qalt-server.cmd --preset exact --port 8096 --no-auto-snapshot --snapshot-namespace bench32`. Run `python tests/deepseek_bench.py --port 8096 --suite exact --tokens 192` for four greedy prompts in both orders with reasoning off and ten short correctness checks. Use `--suite exact-chat` for reasoning-enabled streaming on a trace, logic, interval merge and follow-up. Both suites clear KV state.

Before launch, set `$env:QALT_IO_STATS='1'` in PowerShell for optional `expert_io` counters. Decode reads and uploads include rejected drafts. Host waits can overlap GPU work. Only `ssd_mb_tok` includes prefill. Set `$env:QALT_LEGACY_CACHE='1'` to compare the old cache path. Remove those environment variables after testing.

`--suite exact-quality` clears KV and streams the same ten checks with low reasoning, temperature 0.6, top-p 0.95 and an 8192-token total output allowance. Format violations count as failures.

`--suite exact-reuse` generates an interval merge function with low reasoning at temperature zero. It runs the same follow-up with and without KV reuse and checks that both reasoning and answer match when the 1214 chat template replaces the final thinking delimiter.

The experimental `.\qalt-turbo.cmd` forwards to `.\qalt-server.cmd --preset turbo --turbo-thinking-limit 256`. The limit applies only to OpenAI-compatible Turbo chats with `reasoning_effort="low"` and no tools. Use `--turbo-thinking-limit 0` to disable it.

With a limit, the server reserves roughly half of a short output allowance for the answer. For budgets of 64 tokens or more, it looks for a sentence ending in the last quarter of the budget. If still thinking, it inserts the end-of-thinking marker at a complete verification and UTF-8 boundary. For the first 48 answer tokens, Turbo returns to Balanced routing before switching back at a verification boundary. Manual numeric RAM caps prevent this policy change. Early termination can reduce accuracy. Check `thinking_limited` in the response or the streaming usage event.

For a dedicated test run, launch `.\qalt-turbo.cmd --port 8096 --no-auto-snapshot --snapshot-namespace bench31` and run `python tests/deepseek_bench.py --port 8096 --suite speed`. Each suite clears KV state. Avoid running it on a shared server.

- `speed` measures four prompts in both orders at temperature zero with reasoning off. `quality` checks Fast and Turbo.
- `chat` streams eight requests, including a follow-up, at temperature 0.6, top-p 0.95 and low reasoning with up to 8192 tokens. Compare `content_s` (first visible answer) with `wall_s` (completion). Inspect generated code before testing it.
- `audit` compares Exact and Turbo on ten scored prompts and one free-form question with reasoning off. `interactive` runs the six extra scored prompts in streaming low-effort mode. Review factual explanations separately.

On DeepSeek, `balanced` and `fast` keep at least four of six experts during decoding (`floor=4`). For Balanced and Fast the chat server discourages repeated cycles and stops persistent loops. The dashboard starts at temperature 0.6.

Change presets while idle in the dashboard or start with `.\qalt-server.cmd --preset exact`.

Rebuild with `.\build.cmd --universal` before using Turbo. Choose **Turbo (beta)** in the dashboard or run `.\qalt-server.cmd --preset turbo`. Auto prefill uses Full for up to 128 uncached tokens, VRAM and RAM for 129-512, and VRAM only for longer inputs. This experimental cutoff trades some first-token latency for broader expert coverage on short prompts. Override it in the Prefill menu. Check the actual choice in `timings.effective_prefill`. The v1.2.0 table compares Exact and Adaptive only.

For a paired test, start a dedicated server with `.\qalt-server.cmd --port 8096 --preset fast --tc-prefill --prefill-vram-only --no-auto-snapshot --snapshot-namespace bench28`. Once loaded, run `python tests/deepseek_bench.py --port 8096 --rounds 2`. This resets all active KV slots, alternates order and prints JSON lines with answers, finish reasons and engine timings. Expert caches remain warm. Review the text and check incomplete answers separately.

</details>

## Linux and multi-GPU

For **Glimmer INT4** on one RTX 3090, see the [Linux quick start](#linux-single-gpu-rtx-3090-quick-start). **Mistral Nano 128K / 256K** has its own [CUDA backend and build instructions](nano/README.md). The commands below install **DeepSeek 1214**.

For two 24 GB RTX 3090s, see [Linux installation and upgrades](docs/LINUX_MULTIGPU.md). Wave 3 `turbo` is the default, with `speed` and `split` available separately. Set `CUDA_HOME` to CUDA 13.2. On first install, [prepare the external model directory](linux3090/README.md#prepare-the-model) from seven GGUF shards after installing the acceleration assets.

```bash
export DEPLOY="$HOME/qalt-3090"
python3 src/install_1214.py
# First install only: prepare the model here.
python3 linux3090/stage.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" --check
python3 linux3090/run.py "$DEPLOY"
```

Wave 2 peaked at **48.35 tok/s** on a clean host and measured **37.02 tok/s** in `exact`. Wave 3 defaults measured 36.28 tok/s in a separate session. See [ablation results and `--pin-mib` guidance](docs/LINUX_MULTIGPU.md#measured-decode-speed). The Linux add-on stages a separate copy of the pinned sources. [Compare installations with `verify_single.py`](linux3090/README.md#windows-verification).

## Roadmap

Verify single-GPU output parity on Linux and measure peer transfers and failure recovery across devices.

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md) for build checks. Include GPU, quantization, routing preset and prompt length with benchmark reports. **Star [QALT](https://github.com/kea9997/QALT)** to find the project again or share it with someone sizing a local inference rig.

## License

[MIT](LICENSE) · [ggml attribution](src/LICENSE-ggml.txt). Model and tokenizer licenses apply separately.
