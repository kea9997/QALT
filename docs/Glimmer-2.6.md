# QALT 2.6.0 · Glimmer

## Watch inference

Open the [Glimmer console](http://127.0.0.1:8089/). Chat and monitoring share a single status poller. The original `/chat` and `/flow` bookmarks both reach this console. The mobile status bar expands the monitor above the conversation without clearing your draft.

- Compare the current or last prefill rate, decode rate and first-token latency with their averages since the model loaded. Select **Speed** for up to 100 requests, CSV export and the benchmark link. The dashed line marks the cumulative rate.
- The GPU card shows utilization, power, temperature and memory. Expand system details for RAM, CPU, drive, cache and draft counters.
- Select a block or layer in the DFlash diagram. Pink markers identify five hidden-state taps. The bar shows measured counts of reused input, fresh input and output. The static diagram describes the architecture. Individual layer timings are unavailable.
- The **Slots** tab shows each batch lane. The sum of active decode rates uses each slot's own first-token time. This differs from the single request rate and from the end-to-end measurements below.

- Open [Token usage](http://127.0.0.1:8089/#usage) for today, the last seven days and lifetime totals. The optional API equivalent uses prices you set locally. Reused input is a subset of prompt tokens. Actual paid API savings are unknown. [Persistence and Windows tray setup](../glimmer/README.md#token-usage-and-live-activity).
- Windows sign-in controls appear on loopback only when a local launcher and matching shortcut templates have been provisioned. The portable kit leaves Windows startup unchanged.

![QALT chat and live monitor](assets/flow.png)

The screenshot shows a two-turn Python example. Token totals are limited to those two demo requests. The benchmark below uses a separate harness.

## Direct comparison on 2026-12-28

One RTX 5090 Laptop GPU, Windows, Muse Glimmer 1.5 30B NVFP4 Uncensored, stock DFlash 2, greedy, context 262,144, up to four running slots. All three engines ran locally on the same machine. The harness checks identical prompt token hashes, date, output lengths and caps. Caches are cold for each request. Basalt uses its packaged weights, NVFP4 KV and local BGEN pipes. QALT uses its native paged KV and in-process scheduler. Differences include engine-specific precision, scheduling and transport. The engines do not produce identical text.

One warm-up and three timed passes per engine. Rates in output tokens per wall second use median pass throughput. Each complete pass generates 2,944 tokens across 18 requests. The total uses summed wall times.

| Workload | [Basalt 0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) | QALT 2.5 | QALT 2.6 | vs Basalt |
| --- | ---: | ---: | ---: | ---: |
| Uneven caps | 190.99 | 225.07 | 224.01 | +17.29% |
| Equal caps | 239.18 | 256.98 | 255.54 | +6.84% |
| Long input first | 53.36 | 55.48 | 55.56 | +4.11% |
| Refill | 87.07 | 93.29 | 93.94 | +7.90% |
| Sparse code edits | 364.44 | 306.31 | 375.17 | +2.94% |
| **Total** | **151.85** | **157.46** | **162.83** | **+7.23%** |

Throughput improved by 22.48% on edits and 3.41% overall relative to 2.5. Equal and uneven batches were slightly slower than 2.5. Power and timing variation can move small margins. Median first-token latency was lower than Basalt on 17/18 requests. SQL took 0.5355 s versus 0.5138 s. Median completion was earlier on 17/18. Rust took 2.7295 s versus 2.7085 s. All 54 timed QALT output hashes matched the contiguous QALT serial control.

## Changes and limits

- The greedy edit path looks for code fences in the final 32,768 input tokens. After an 8–32 token suffix match it proposes 15 following source tokens in a linear tree. Only target predictions can become output. Mismatches fall back to normal proposals. Each matched lane gets one pass per scheduler round.
- Independent draft KV writes, attention and accepted-path commits for two to four lanes share CUDA grids. Each stage retains its dependency barrier. Per-slot cache pointers, positions, accepted counts and masks remain separate. The SM120 regression compares outputs and ring contents bit for bit with separate launches.
- The timed edit case changes one identifier per file in Python, TypeScript, Rust and SQL, capped at 256 tokens per request. A separate full-file check at the production API settings below used a 1,024 token cap. All four returned the expected fenced text with only the requested substitution.
- The [Fresh100 API run](glimmer-2.6-api100.jsonl) used KO-DFlash2, temperature zero, low reasoning and four clients. All 100 responses had visible text and stopped naturally. All 19 exact checks passed. The other 81 cases have no exact-answer oracle.

## Reproduce

Use the [2.4 setup](Glimmer-2.4.md) for model paths. Pass the same model and assistant to both engines, and point Basalt at the matching pack. To measure 2.5, run the same benchmark module with the 2.5 engine imports.

```sh
python -m glimmer.bench_continuous --engine basalt --slots 4 --date 2026-12-28 --cases uneven equal long-first refill edit --repeat 3 --output basalt.jsonl
python -m glimmer.bench_continuous --engine qalt --slots 4 --date 2026-12-28 --cases uneven equal long-first refill edit --repeat 3 --output qalt.jsonl
python -m glimmer.bench_continuous --engine serial --no-paged-kv --date 2026-12-28 --cases uneven equal long-first refill edit --repeat 0 --output serial.jsonl
python -m glimmer.bench_continuous report docs/glimmer-2.6-4slots.jsonl --aggregate
python -m glimmer.bench_continuous report docs/glimmer-2.6-baseline.jsonl --aggregate
```
