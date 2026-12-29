# QALT · Local CUDA inference

[한국어](README_KO.md) · [日本語](docs/START_JA.md) · [简体中文](docs/START_ZH.md) · [Benchmarks](docs/GLOBAL.md#measurements) · [Advanced models](REFERENCE.md) · [MIT](LICENSE)

**Run Muse Glimmer 1.5 30B on a 24 GB GPU.** QALT 2.9 reuses shared prompt prefixes, grows the RTX 3090 KV cache on demand and brings Quality 500 comparisons to TokSpeed.

[![QALT chat and live inference console](docs/assets/flow.png)](docs/Glimmer-2.7.md)

[**Download v2.9.0**](https://github.com/kea9997/QALT/releases/download/v2.9.0/QALT-v2.9.0.zip) · [Watch the demo](docs/assets/demo.mp4) · [Share a GPU result](https://github.com/kea9997/QALT/issues/new?template=benchmark.md) · [Star QALT](https://github.com/kea9997/QALT)

## 2.9 · Faster repeated prompts and TokSpeed

- **Repeated context.** With an 8,192-token shared prefix, median time to first token on the three requests after warm-up fell from 2.55 to 1.09 seconds on an RTX 5090 Laptop and from 4.92 to 1.79 seconds on an RTX 3090. The first two requests can take longer.
- **Memory.** The single-GPU SM86 INT4 worker allocated 3,120 MiB less at startup in the test configuration. Dynamic FP16 is the default. Experimental INT8 can change outputs and requires explicit opt-in. [Measurements and limits](docs/Glimmer-2.9.md)
- **Compare on [TokSpeed](https://tokspeed.dev/#/engines).** Open Benchmark Center → TokSpeed to preview aggregates, compare matching runs, or export a card. Publishing is optional. Prompts and answers stay local. [Export guide](docs/QUALITY500.md#tokspeed-export-in-29)

![TokSpeed comparison of two RTX 5090 Laptop Quick runs](docs/assets/tokspeed-en.png)

One Quick run per build, both 49/50. Decode speed varies with load. QALT and TokSpeed share a developer.

## Benchmark Center

Open [Benchmark Center](docs/Glimmer-2.8.md) in the Glimmer console. Watch GPU power, temperature and memory during a run, inspect incorrect answers and share a PNG summary or an offline report. The console keeps benchmark traffic separate from chat statistics.

On **Windows NVFP4**, run [Quality 500](docs/QUALITY500.md) with 50, 100 or 500 prompts. Competitive runs Basalt 0.12.0 and QALT back to back with matching inputs. It requires a separate Basalt installation and matching model pack. Linux INT4 supports the dashboard and saved reports. The older speed check remains available at `/benchmark/speed`.

[Mobile view](docs/assets/center-live.png) · [Context charts](docs/assets/center-mobile-charts.png) · [Setup and limits](docs/Glimmer-2.8.md)

## 2.7 · GPU timing and usage by client

The [console](docs/Glimmer-2.7.md) shows NVFP4 prefill, draft, verification and KV timings alongside accepted tokens by slot. Compare monthly local tokens with imported cloud totals. Prices are user estimates. Managed Windows installs support updates and rollback.

| RTX 5090 Laptop · up to four slots | Basalt 0.11.0 | QALT 2.7 | Change |
|---|---:|---:|---:|
| Unequal output lengths | 188.72 | 217.57 | +15.28% |
| 16K input followed by a short request | 52.63 | 55.14 | +4.77% |
| All 18 requests | 150.28 | **160.67 tok/s** | **+6.92%** |

Median of six timed passes including queueing and prefill. Code edits were within measurement variation (+0.66%). Overall throughput was 0.35% below a separate 2.6 run. A [separate API check](docs/glimmer-2.7-api100.jsonl) yielded 19/19 exact answers and 100/100 visible, naturally completed replies. [Method and reproduction](docs/Glimmer-2.7.md)

## 2.5 · Faster follow-ups and concurrent chats

Send a stable `X-QALT-Session` header for each conversation to reuse its prompt cache across tool calls. QALT checks typed tool arguments before streaming them. On supported SM120 NVFP4 GPUs, up to four requests share the attention kernels while keeping separate KV state. [Client setup and limits](docs/Glimmer-2.5.md#client-setup)

**14/14 requests had lower median time to first token and lower median completion time** than Basalt 0.11.0 on one Windows RTX 5090 Laptop GPU. We timed the same 14 requests three times after warm-up, with a four-slot limit.

| Four-slot queue | Basalt 0.11.0 | QALT 2.5 |
|---|---:|---:|
| Throughput including prefill | 115.32 tok/s | **121.80 tok/s** |
| Time to generate 1,920 tokens | 16.65 s | **15.76 s** |

Across the 42 individual timings, QALT delivered the first token sooner 41 times and finished sooner 38 times. The smallest median first-token lead was 8 ms. These rates include queue time. Basalt used native pipes and QALT ran in process. [Protocol, data and trade-offs](docs/Glimmer-2.5.md#packed-attention-and-four-slot-retest)

In a separate [Fresh100 run](docs/glimmer-2.5-packed-api100.jsonl) with KO DFlash 2, all 100 responses returned visible text and stopped naturally. All **19/19** answers with references were correct. The other 81 were unscored.

## 2.4 · [Paged KV and dynamic batching](docs/Glimmer-2.4.md)

**Memory and controls.** On supported NVFP4 devices, paging starts automatically at a configured context of 32,768 tokens. On this GPU the global KV cache alone mapped 52 MiB for the first 8,192 positions and 936 MiB at 262,144. The server still checks full-context memory at startup.

- In `python -m glimmer.local_api`, set `--max-batch-size` from 1 to 4. The default is 4. Choose 1 to disable batching.
- `--no-paged-kv` selects contiguous storage with up to two active requests. Devices without CUDA virtual memory support use this fallback automatically.

## 2.3 · Continuous batching and chunked prefill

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

Extract the [**2.9.0 source kit**](https://github.com/kea9997/QALT/releases/download/v2.9.0/QALT-v2.9.0.zip) to a writable folder. Install 64-bit Python 3.13 with the Windows launcher and a CUDA 13 compatible driver. Allow 25 GB free disk space.

1. Double-click **`qalt-install.cmd`**. It checks GPU 0 and installs pinned dependencies in the local virtual environment.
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
