# QALT 2.4 development · Paged KV and dynamic batching

On an RTX 5090 Laptop GPU (24 GB), the 4-slot run processed 1,920 output tokens across 14 requests in a median **15.48 seconds**. [Basalt 0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) took 16.83 seconds. This measures the whole queue including input processing, so it cannot predict the decode rate of a single chat.

## Measured throughput

Each cell gives generated tokens per second including prefill and queue time. Each total uses the median rate across three complete passes. The per-case medians are reported separately.

| Workload | Basalt 2 | QALT 2 | Change | Basalt 4 | QALT 4 | Change |
|---|---:|---:|---:|---:|---:|---:|
| Mixed output limits | 144.00 | 164.02 | +13.90% | 189.37 | 226.91 | +19.82% |
| All outputs 128 | 161.51 | 200.00 | +23.83% | 235.07 | 256.76 | +9.23% |
| 16,206-token input first, then one short request | 52.72 | 55.09 | +4.51% | 52.59 | 55.15 | +4.86% |
| 16,206-token input third | 76.21 | 84.72 | +11.17% | 86.52 | 91.93 | +6.26% |
| **All 14 requests** | **98.13** | **109.94** | **+12.04%** | **114.06** | **124.01** | **+8.73%** |

[Two-slot measurements](glimmer-2.4-2slots.jsonl) · [Four-slot measurements](glimmer-2.4-4slots.jsonl) · [Workloads and checks](../glimmer/bench_continuous.py)

- Measured on Windows on 2026-12-28. The [target and stock DFlash 2 assistant](Glimmer-2.1.md), token IDs, chat date, low effort, greedy selection, output lengths, end tokens, 262,144 context setting and maximum active slots matched. The latest stable Basalt Windows archive at test time had SHA-256 `9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65`.
- Each engine ran alone. The timer starts with the complete backlog available and ends when the final request finishes. Four outputs use limits 192, 64, 128 and 192 in the mixed and long-third cases. The long-first pair uses 128 each. Trials exclude model loading, tokenization, HTTP and one warm-up. No prompt reuse, QALT numeric grammar or answer budget was enabled in the timed runs.
- Basalt uses its native subprocess interface with pipe overhead and its NVFP4 cache option. QALT runs in-process with BF16 local and NVFP4 global KV. Each engine chooses its own scheduling and speculative execution. Under a ceiling of four the long-third workload reached three simultaneous active requests on Basalt and four on QALT. The long-first pair used two on each engine.
- The serial reference uses QALT with a contiguous cache. All 84 timed QALT completions matched the corresponding serial token digests. Outputs differed across engines. Laptop power limits and thermal conditions vary. Three passes on one GPU provide a local comparison only.

## Runtime

`python -m glimmer.local_api` defaults to automatic paging for NVFP4 contexts of at least 32,768 tokens on supported devices. The 13 global layers reserve fixed virtual addresses. CUDA maps physical pages for token data and scales as needed. On this device the first 8,192 positions use 52 MiB of global KV versus 936 MiB at 262,144. Those figures exclude weights, local attention rings, draft memory and workspace. Four short prompts initially mapped 208 MiB total. Later trials retained 260 MiB after the long prompts. The full-context startup memory check remains in place.

- `--max-batch-size 1|2|3|4` sets a ceiling, default 4. One disables parallel scheduling. `--no-paged-kv` or `QALT_PAGED_KV=0` selects contiguous storage with at most two lanes. Unsupported VMM devices automatically use the contiguous path.
- The scheduler checks the head of the FIFO and available VRAM before admission. It can release idle secondary rings and pages before a larger request. Active requests keep their KV addresses while the 16 verification rows change from 4+4+4+4 to 8+4+4, 8+8 and finally 16. Each secondary slot has an independent context of at most 65,536 tokens. Oversized requests wait for the primary.
- Three or four lanes share draft projections with independent draft attention. Two lanes retain full-width draft attention. The target verifies each lane with separate positions, candidate paths, sampling state and cache commits. The default 4,608-token prefill chunk and full global attention preserve the prior precision policy on this GPU.
- `GET /metrics` exposes per-lane global mappings, secondary ring bytes and active and peak slots under `kv` for the paged backend. Response `effective_settings.batch_size` gives the largest decode group used for that request. `batch_index` records admission order.

## Quality and recovery

The [contiguous serial control](glimmer-2.4-flat.jsonl) and [paged run](glimmer-2.4-paged.jsonl) matched on all 19 machine-checked Fresh100 answers, four retrieval prompts spanning 8,255 to 16,495 input tokens, and two reused slots. All 25 ended with a stop token, with visible answers and no loop flags. The long retrieval set ran with four active slots. After releasing their pages and secondary rings, mapping the entire 936 MiB primary, releasing it and repeating those four prompts, all four token sequences matched again. This exercises address reuse and allocation at 262,144 tokens. The largest actual prompt in this check was 16,495 tokens.

A pressure test uncovered a failure when a longer second request needed more pages after four slots had run. Admission now frees idle tail slots before declining the batch. The throughput runs preceded this pressure fix. The complete allocation and quality tests passed after the fix.

A separate local API test used KO DFlash 2. Four staggered requests, including a 9,461-token prompt, two synthetic tool calls and a sampled response, matched their individual controls. No real tool was executed. Seven streamed pairs matched serial output, including tools, sampling, mixed modes, follow-ups and a long prompt. Prefix state was reset between these tests. The [earlier cold-versus-reused prefix caveat](Glimmer-2.3.md) still applies.

With four HTTP clients submitting [Fresh100](../glimmer/fresh100.py) in its original order, all 100 responses included visible text and returned `finish_reason=stop`. The 19 questions with reference answers all matched. This used the original token limits, temperature 0, low effort and the server's default concise and answer policies. No client continuation or retry was used. Of the 100 requests, 86 reached a decode batch of four, four reached three, and ten ran singly. [Per-request results](glimmer-2.4-api100.jsonl) include a digest of the visible answer and the original cap. These API checks are separate from the stock-assistant timing comparison. The other 81 responses have no exact-answer score.

## Reproduction

Run these checks against the saved measurements without a GPU.

```powershell
python -m glimmer.bench_continuous report docs/glimmer-2.4-2slots.jsonl --aggregate
python -m glimmer.bench_continuous report docs/glimmer-2.4-4slots.jsonl --aggregate
python -m glimmer.bench_kv_quality report docs/glimmer-2.4-flat.jsonl docs/glimmer-2.4-paged.jsonl
```

For fresh measurements, use a dedicated GPU and the [2.1 model setup](Glimmer-2.1.md). Override `--model`, `--assistant`, `--exe` and `--pack` as needed. Use the same tokenizer and target weights in every command.

```powershell
python -m glimmer.bench_continuous --engine serial --no-paged-kv --repeat 0 --date 2026-12-28 --output serial.jsonl
foreach ($n in 2,4) {
    python -m glimmer.bench_continuous --engine basalt --slots $n --repeat 3 --date 2026-12-28 --output "basalt-$n.jsonl"
    python -m glimmer.bench_continuous --engine qalt --slots $n --repeat 3 --date 2026-12-28 --output "qalt-$n.jsonl"
    python -m glimmer.bench_continuous report "basalt-$n.jsonl" "qalt-$n.jsonl" --serial serial.jsonl --aggregate
}
python -m glimmer.bench_kv_quality --mode flat --date 2026-12-28 --output flat.jsonl
python -m glimmer.bench_kv_quality --mode paged --stress-remap --date 2026-12-28 --output paged.jsonl
python -m glimmer.bench_kv_quality report flat.jsonl paged.jsonl
```
