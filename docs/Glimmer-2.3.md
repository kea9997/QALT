# QALT 2.3.0 · Continuous batching measurements

## Continuous batching and chunked prefill

The Windows SM120 NVFP4 server admits up to two live requests. After each committed block it can refill a finished slot while the other request continues. A scheduling round accepts at most 32 requests, then yields to the server for maintenance. The queue head stays in place if it needs the ordinary generation path. Tool recovery drains active GPU work first. `--no-pair-decode` returns to sequential processing.

When two requests are ready and the first prompt exceeds both 1,024 tokens and twice the length of the other, the shorter prompt gets its first token first. Between nonfinal prefill chunks the scheduler checks for a new peer or advances the active peer by a full draft verification step. The engine keeps the original chunk shape (4,608 tokens here) and switches only after target and draft KV updates are enqueued on the owner stream. Each long lane can use shared global attention independently from position 4,096. The [2.2 eligibility rules](paired-sampling.md) still apply, including the 2,048-token prefix reuse threshold and secondary context limit.

Inspect `effective_settings` in the JSON response or final streaming usage event. `batch_index` is the admission ordinal within the round. `prefill_yields` counts peer decode steps during this prompt's prefill. `draft_mode=paired` identifies actual shared target verification. A solo eligible request can also wait for later arrivals in the two-slot scheduler, which reserves the second KV slot even if no peer arrives.

## Results on one RTX 5090 Laptop 24 GB

On 2026-12-28 KST, the latest stable [Basalt Windows x64 release](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) was 0.11.0. The archive matched GitHub's SHA-256 `9858b53058cb57808cb44b49049cc90360767dee3efe430eceeefa06fdb1db65`. The measured executable matched the archived binary.

| Workload | Input tokens in submission order | Output limits | Basalt tok/s | QALT tok/s | Gain |
|---|---|---|---:|---:|---:|
| Uneven | 170, 170, 175, 174 | 192, 64, 128, 192 | 143.78 | 165.18 | 14.88% |
| Equal | 170, 170, 175, 174 | 128 each | 162.28 | 191.85 | 18.22% |
| Long first | 16,206, then 170 | 128 each | 53.20 | 54.59 | 2.61% |
| Long refill | 170, 170, 16,206, 174 | 192, 64, 128, 192 | 76.15 | 83.53 | 9.69% |

The second request in the long-first case received its first model token at 0.059 s with QALT and 3.540 s with Basalt. This includes the effect of shorter-first scheduling. The short request completed at 4.562 s and 4.700 s respectively. Individual response times can regress. In the equal case the second request completed at 1.204 s with QALT and 1.163 s with Basalt.

### Conditions and limits

- Both engines used the same [Bzzimmy NVFP4 target and stock Meta DFlash 2 assistant](Glimmer-2.1.md), identical input token hashes and date, greedy decoding, low effort, two slots, 262,144 context setting, common stop IDs and no prompt reuse. QALT's answer budget and numeric grammar were disabled. All four cases reached identical output counts, 1,920 tokens per complete pass.
- The engines ran separately. The full queue is available from time zero and the next request is submitted upon slot completion. The clock includes prefill, queueing and decode through the last completion. Basalt uses native stdin and stdout including pipe overhead. QALT runs in process. Tokenization, HTTP and model loading are excluded. Basalt uses its NVFP4 KV configuration, QALT uses BF16 local and NVFP4 global KV. Each engine controls its own kernels and draft policy.
- Medians exclude trial zero and use three timed passes. Laptop power and clocks vary. The smallest difference is sensitive to run conditions. [Raw measurements](glimmer-2.3.jsonl) include a separate QALT serial control. All 14 requests matched the serial token digests in every QALT pass. Different engines generated different text. This benchmark measures throughput at fixed work and does not score answer quality.
- An experimental 2,048-token chunk changed the digest on the long prompt. Keeping the native chunk restored agreement. In a separate KO DFlash 2 API test, seeded output differed between a cold 9,461-token prompt and reuse of 9,460 tokens in both the normal and continuous paths. Under the same cache conditions the outputs matched.
- Separate local API checks with KO DFlash 2 included four staggered requests, two prefill yields during a 9,461-token prompt, synthetic tools with validated arguments, an incompatible stop request and seven streaming pairs compared against individual controls. No tool was executed.

## Reproduction

Run the saved comparison on CPU from the project root.

```powershell
python -m glimmer.bench_continuous report docs/glimmer-2.3.jsonl
```

For fresh measurements, use a dedicated GPU and the [2.1 setup](Glimmer-2.1.md). Override `--model`, `--assistant`, `--exe` and `--pack` to point to the same target, assistant, verified executable and converted pack.

```powershell
python -m glimmer.bench_continuous --engine basalt --date 2026-12-28 --repeat 3 --output basalt.jsonl
python -m glimmer.bench_continuous --engine serial --date 2026-12-28 --repeat 0 --output serial.jsonl
python -m glimmer.bench_continuous --engine qalt --date 2026-12-28 --repeat 3 --output qalt.jsonl
python -m glimmer.bench_continuous report basalt.jsonl qalt.jsonl --serial serial.jsonl
```
