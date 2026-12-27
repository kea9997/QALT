# QALT 2.1 development measurements on one RTX 5090 Laptop

## Setup

On 2026-12-28 KST the G16 ran one resident engine at a time on Windows with a 24 GB RTX 5090 Laptop GPU. The benchmark compares the NVFP4 path on this development branch with the [official Basalt 0.11.0 Windows x64 release](https://github.com/jesdga95/basalt/releases/tag/v0.11.0). The downloaded archive matched GitHub's SHA-256 digest `9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65`.

Both engines used the pinned Bzzimmy Muse Glimmer 1.5 30B NVFP4 Uncensored weights and stock Meta DFlash 2 assistant. Basalt read the existing [verified pack](G16.md) with NVFP4 KV and two running slots. QALT kept its usual BF16 local ring and NVFP4 global KV. Each used a 262,144-token context setting, low reasoning effort, greedy selection, common stop IDs, the same rendered token IDs and no prompt reuse. Model loading, tokenization and one full warm-up round are excluded. Results are medians of three subsequent passes. Laptop power and clocks varied.

Timing starts at the resident engine boundary. Basalt receives token IDs through its native stdin protocol. QALT receives token IDs in-process. Basalt's pipe overhead is included. These numbers exclude HTTP, chat templates and network transit. Both engines run their own attention kernels and speculation policies. QALT's answer-budget and number-format constraints were off for this comparison.

## First token on a fresh document

Each request retrieves a six-digit tracking number from one third of the way through a generated shipping log, with up to 96 generated tokens. All nine timed retrievals were correct on each engine. The listed lengths are actual tokens, with whole records retained. Time to first token includes the first decoding step.

| Input tokens | Basalt TTFT | QALT TTFT | Reduction |
|---:|---:|---:|---:|
| 4,015 | 0.783 s | 0.691 s | 11.7% |
| 15,583 | 3.313 s | 3.071 s | 7.3% |
| 31,007 | 7.323 s | 6.863 s | 6.3% |

## Two independent simultaneous requests

The short pair asks for a Python LRU cache and a coral reef article. The long pair requests two different Python programs based on shipping and weather data. Each request generates exactly 256 tokens including reasoning. Aggregate throughput divides 512 by wall time until both requests finish. This is a fixed-length throughput test. It does not grade writing or code quality.

| Input tokens | Basalt tok/s | QALT tok/s | Throughput gain | Basalt second TTFT | QALT second TTFT |
|---:|---:|---:|---:|---:|---:|
| 170 + 170 | 138.5 | 173.6 | 25.3% | 0.156 s | 0.123 s |
| 4,206 + 3,471 | 111.7 | 132.7 | 18.7% | 1.605 s | 1.356 s |

The measured cases cover two simultaneous greedy requests. Performance with more clients, different GPUs, sampling or tools remains unmeasured. The two engines may produce different token sequences. [Raw runs](glimmer-2.1.jsonl) include trial zero, input and output hashes, actual lengths and both response times. A preliminary Basalt run overlapped a GPU memory test and was replaced in full with an isolated run.

A separate serial check matched all four QALT output hashes across 1,024 tokens. A 38,719-token retrieval crossed the 32,768-token graph boundary and returned the correct number. These extra checks appear as `serial=true` in the data and are excluded from the medians. In a separate local HTTP smoke test with a dashboard and the 262,144-token setting, both JSON and streaming completions reported `paired` and returned the same visible text as their individual controls. A third pair missed the scheduling window and completed serially.

## Using the scheduler

The NVFP4 local API waits up to 4 ms for a second eligible chat. One CUDA owner processes the two prefills sequentially and shares a 16-row target verification pass between two independent eight-row draft trees. Each lane has its own target and draft KV, prompt positions, accepted path, answer budget, EOS and repetition state. A single remaining lane returns to the full tree. The dashboard records both turns and tracks one live stream. Check `effective_settings.draft_mode` for `paired` in JSON responses or the final usage chunk of a stream.

The second slot is allocated lazily, from 8,192 to 65,536 tokens according to available VRAM. The primary context is unchanged. Cold loads, incompatible settings, explicit stop sequences, sampled requests, tool calls, images, multi-turn histories, constrained numeric answers and insufficient room use the regular queue. No prompt is shortened to fit. Use `--no-pair-decode` with `glimmer.local_api` to disable coalescing.

For long prompts, CUDA graph keys include the live prefix rounded up in 32,768-token buckets. Global KV panel construction skips unused capacity. Four adjacent FP4 tiles now write contiguous 128-byte segments. Randomized GPU checks of both restore kernels matched the previous layouts byte for byte on five projection shapes. The short timing differences against 2.0 on single requests were mixed. The clearest change from 2.0 is the time the second simultaneous request spends waiting.

## Reproduction

Use a dedicated GPU, the [pinned weights](../glimmer/download_nvfp4.py) and the Windows environment described in [G16.md](G16.md). Run the commands from the project root. Supply paths to the verified executable and converted model if different from the local defaults. The report checks input hashes, dates, context, limits, trial coverage, exact retrieval and fixed paired output counts.

```powershell
$p = ".\.venv\Scripts\python.exe"
& $p -m glimmer.bench_concurrent basalt --date 2026-12-28 --ctx 262144 --repeat 3 | Set-Content -Encoding utf8 basalt.jsonl
& $p -m glimmer.bench_concurrent qalt --date 2026-12-28 --ctx 262144 --repeat 3 | Set-Content -Encoding utf8 qalt.jsonl
& $p -m glimmer.bench_concurrent report basalt.jsonl qalt.jsonl
```

For an in-process serial reference add `--serial` to the QALT run. To check the smaller context used in development, pass `--ctx 65536 --date 2026-12-27` to both engines.
