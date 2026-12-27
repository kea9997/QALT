# QALT · Local CUDA inference

[한국어](README_KO.md) · [日本語](docs/START_JA.md) · [简体中文](docs/START_ZH.md) · [Benchmarks](docs/GLOBAL.md#measurements) · [Advanced models](REFERENCE.md) · [MIT](LICENSE)

**Run Muse Glimmer 1.5 30B on a 24 GB GPU.** On an RTX 5090 Laptop, QALT 2.3.0 can start a queued chat as soon as either of two running chats finishes. Use an OpenAI-compatible client or the local dashboard.

[![QALT 2.0 with two RTX 3090s. Short-suite throughput at concurrency 1 and 2.](docs/assets/global.png)](docs/GLOBAL.md)

[**Download v2.3.0**](https://github.com/kea9997/QALT/releases/download/v2.3.0/QALT-v2.3.0.zip) · [Watch the demo](docs/assets/demo.mp4) · [Share a GPU result](https://github.com/kea9997/QALT/issues/new?template=benchmark.md) · [Star QALT](https://github.com/kea9997/QALT)

## New in 2.3 · Continuous batching and chunked prefill

QALT can advance one chat while reading a long prompt for another. In a test with a 16,206-token prompt followed by a short request, the short request received its first model token at **0.059 s** with QALT and 3.540 s with Basalt. The short answer finished at 4.562 s and 4.700 s respectively.

| Workload | Basalt 0.11.0 | QALT 2.3 | Throughput gain |
|---|---:|---:|---:|
| Four requests with different output lengths | 143.78 tok/s | **165.18 tok/s** | +14.9% |
| Four requests with 128 output tokens each | 162.28 tok/s | **191.85 tok/s** | +18.2% |
| Long prompt followed by a short request | 53.20 tok/s | **54.59 tok/s** | +2.6% |
| Long prompt third in a queue of four | 76.15 tok/s | **83.53 tok/s** | +9.7% |

Aggregate throughput includes prompt processing and queue time. Medians of three warm runs per workload on one RTX 5090 Laptop, using the same NVFP4 weights, stock Meta DFlash 2, greedy settings, token IDs and output counts. Both engines used two slots. Basalt used native pipes and QALT ran in process. Individual request latency can increase. [Reproduce the comparison](docs/Glimmer-2.3.md) · [Raw records](docs/glimmer-2.3.jsonl)

## 2.2 · Concurrent tool calls and sampling

On one RTX 5090 Laptop, two sampled chats finished in **2.917 s** together versus 3.659 s in sequence. With one sampled chat and one tool request, the tool response arrived after **0.617 s** while the longer chat continued.

| Two requests | Sequential | Concurrent | Throughput gain |
|---|---:|---:|---:|
| Two sampled chats | 3.659 s | 2.917 s | **25.5%** |
| Two tool calls | 0.831 s | 0.789 s | **5.2%** |
| Sampled chat and tool call | 2.881 s | 2.751 s | **4.7%** |

Medians of three warm runs on QALT 2.2 with KO DFlash 2. All 56 paired outputs matched their serial controls in these tests. Individual requests may take longer. Fixed seeds can yield different answers from 2.1. [Eligibility and reproduction](docs/paired-sampling.md) · [Measurements](docs/glimmer-2.2.jsonl)

## QALT 2.1 and Basalt 0.11.0

On one RTX 5090 Laptop, QALT returned the first token **6.3–11.7% sooner** than Basalt 0.11.0 on three uncached shipping logs (4,015–31,007 tokens). Both engines retrieved the correct tracking number on all nine timed requests.

| Two simultaneous requests | Basalt 0.11.0 | QALT 2.1 | Gain |
|---|---:|---:|---:|
| Short prompts | 138.5 tok/s | **173.6 tok/s** | +25.3% |
| Long prompts | 111.7 tok/s | **132.7 tok/s** | +18.7% |

Aggregate rates include prefill and 256 generated tokens per request. Medians of three warm runs with the same prompt IDs, NVFP4 target, stock DFlash 2 and 262,144-token context setting. This earlier comparison used greedy text chats. [Method and limits](docs/Glimmer-2.1.md) · [Raw measurements](docs/glimmer-2.1.jsonl)

## Choose your GPU

| Tested hardware | Profile | Start here |
|---|---|---|
| Windows · RTX 5090 Laptop 24 GB | Glimmer NVFP4 + DFlash-2 | [Windows](#windows) |
| Linux · one or two RTX 3090 24 GB | Glimmer INT4 QAT + DFlash-2 per GPU | [Linux](#linux) |
| Linux · two RTX 3090s | Mistral Nano 95B or DeepSeek | [Nano](nano/README.md) · [DeepSeek](docs/LINUX_MULTIGPU.md) |

### Windows

Extract the [**2.3.0 source kit**](https://github.com/kea9997/QALT/releases/download/v2.3.0/QALT-v2.3.0.zip) to a writable folder. Install 64-bit Python 3.13 with the Windows launcher and a CUDA 13 compatible driver. Allow 25 GB free disk space.

1. Double-click **`qalt-start.cmd`**. It checks GPU 0 and installs pinned dependencies in the local virtual environment.
2. Review the [target model](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored) and [assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant) terms before confirming the 19.3 GB download. QALT verifies downloaded files. The default target is a community uncensored variant.
3. Keep the terminal open. The [local dashboard](http://127.0.0.1:8089/) opens in your browser. The first request loads the weights.

Run `qalt-start.cmd --check` for a read-only inspection. Existing users can keep the [manual setup](docs/G16.md).

### Linux

Install the [CUDA and PyTorch prerequisites](glimmer/README.md#build-and-run). Supply the two matching weight directories. From the source root run

```bash
export MODEL=/path/to/INT4
export ASSISTANT=/path/to/INT4-assistant
export QALT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash glimmer/build.sh
python -m glimmer.launch
```

Use `--device 0` for one card or `--no-browser` for a headless machine. With two available cards, QALT starts two independent model copies. The [API](docs/GLOBAL.md#clients) routes requests. Each dashboard stays attached to one GPU.

## Measure performance

Open [Run benchmark](http://127.0.0.1:8089/benchmark) or use [the CLI](docs/GLOBAL.md#measurements). The UI reports wall-clock throughput, time to first visible text, per-request decode, and natural stops.

| Two RTX 3090s · 4 short prompts | Wall time | Completion tokens / wall second |
|---|---:|---:|
| Sequential | 3.824 s | 154.81 |
| Two in flight | 1.936 s | 300.58 |

Medians of three runs per setting on warm INT4 workers. The **1.94×** gain is aggregate throughput. A single conversation uses one GPU. Output lengths varied. [Six runs](docs/global-pool.csv) · [Setup and limits](docs/GLOBAL.md#measurements)

## More

[Full v1.x reference](REFERENCE.md) · [DFlash and Korean models](docs/G16.md) · [SM86 kernels](glimmer/README.md) · [Contributing](CONTRIBUTING.md) · [Report a bug](https://github.com/kea9997/QALT/issues/new?template=bug_report.md)

Code is MIT licensed. [Third-party notices](src/LICENSE-ggml.txt) and model licenses apply separately. Weights and credentials are excluded.
