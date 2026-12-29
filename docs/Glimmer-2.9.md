# QALT 2.9.0 · KV memory and TokSpeed

## Compare saved runs

Select a completed Quality 500 run in Benchmark Center and choose TokSpeed. Review the aggregate or download it for offline transfer. The [engine board](https://tokspeed.dev/#/engines) compares matching runs in browser memory. Publishing a report requires explicit consent and makes a public link and GitHub badge available for up to 90 days. Delete the report using the same browser cookie. Keep the regular full JSON and HTML private. See [the export guide](QUALITY500.md#tokspeed-export-in-29) for the separate SM86 workflow.

## Dynamic allocation

The single-device SM86 adapter now reserves global KV in buckets. Its default `QALT_SM86_KV=auto` retains FP16 K and V. The first bucket holds at most 16,384 positions. A request reserves prompt, output budget and verification headroom before using a CUDA graph. A bucket grows on demand and shrinks after repeated small turns or under memory pressure. Live prefix lengths take precedence. Changing allocation invalidates the captured graphs and rebuilds the tree commit pointers. The adapter requests the replacement before releasing the old allocation, so growth needs temporary headroom.

| QALT_SM86_KV | Storage | Use |
| --- | --- | --- |
| auto | Dynamic FP16 | Default for the single-GPU INT4 adapter |
| static | Fixed FP16 | Original layout without the new SM86 branch cache |
| int8 | Dynamic INT8 with FP16 scales | Experimental, requires Triton on CUDA |

Set the variable before launching the worker. The optional codec stores each group of 32 global head values as 32 signed bytes and a two-byte scale. It expands older rows into a single reusable pair of FP16 attention buffers. The current rows stay in FP16 for that attention pass. Tree selection moves packed rows with their scales. At 262,144 positions the 13 global layers require 3,328 MiB in FP16, or 1,768 MiB for packed rows plus 256 MiB for shared scratch. These counts exclude weights, local rings, the assistant and runtime overhead. Quantization can alter generated tokens. Tight memory alone never turns it on.

## Repeated input

When long text prompts diverge beyond the live sliding window, QALT learns an exact shared token boundary on a repeated request. It saves the last 2,047 local rows at an existing prefill boundary. The next matching request can reuse the live global prefix and recomputes the draft tail. A match needs at least 4,096 shared tokens and more than 2,048 tokens left to prefill. The SM86 adapter keeps at most one extra window (about 78 MiB) when headroom permits. NVFP4 uses its existing three-window budget. Different NVFP4 session namespaces stay isolated. No approximate text matches, disk prefix store or LastKV weights are involved.

## Reproduction

Use an idle RTX 3090. Run the same script against each checkout with the model, assistant, seed, date and power configuration held fixed. The output path must be new. To reproduce the parent baseline, invoke the candidate script by absolute path with the parent checkout on `PYTHONPATH`. Retain the same SM86 kernel build across runs.

```bash
PYTHONPATH="$PWD" QALT_SM86_KV=auto python "$BENCH_SCRIPT" "$MODEL" "$ASSISTANT" auto.jsonl --date 2026-12-29 --device 0
```

The script uses the Quality 500 Quick subset and grader directly on SM86. It runs two warmups and 50 cold prompts, followed by five 12,320-token prompts with a shared first 8,192 tokens. It records token digests and timings. The allocation stress step resizes the pool to 262,144 and replays the last short prompt after shrinking. This tests capacity and cache integrity only. The dashboard's built-in quality runner still requires Windows NVFP4.

## Local comparison protocol

On the RTX 3090, the development build was tested against the v2.8.0 deployment with the same SM86 kernel overlay, INT4 checkpoint, KO-DFlash2 assistant and CUDA device. Runs were ordered baseline, auto, auto, baseline. The second pair included a more stringent allocation stress test. The two auto passes used the same inference path for the 50 cold cases. The timing figures pool the two runs by mode. The 50 cases repeat across runs, so there are only 50 distinct questions. Output equality compares generated token IDs using digests. The INT8 experiment is a separate run.

The RTX 5090 Laptop comparison uses NVFP4 with the same assistant in each arm. The five repeated-context prompts use KO-DFlash2 and an explicit 4,096-token prefill chunk. The first two prompts learn the shared boundary, and the next three test reuse. The table reports the median time to first token on prompts 3–5 and the total wait over all five including setup. Numbers vary with clocks, workload and cooling.

| Device | v2.8 median | v2.9 median | v2.8 sum | v2.9 sum |
| --- | ---: | ---: | ---: | ---: |
| RTX 3090 | 4.924 s | 1.794 s | 24.368 s | 15.005 s |
| RTX 5090 Laptop | 2.548 s | 1.088 s | 13.030 s | 8.988 s |

All five output digests matched on each device. The first two requests can incur extra work. The 5090's first two times rose from 2.72/2.71 s to 2.90/2.83 s. A request must share the exact prefix in a compatible cache for the improvement to apply.

On the 3090, initial PyTorch tensor allocation dropped from 19,853 to 16,733 MiB (3,120 MiB saved). This excludes allocator slack, drivers and unrelated GPU processes. Full-size FP16 allocation still needs the original storage. The optional checkpoint consumes extra memory once a repeat is detected.

## Quick quality and cold inference

| RTX 3090 | Correct | Native stops | Output matches | Seconds per pass | Decode tok/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| v2.8 static FP16 | 48/50 | 49/50 | reference | 40.477 | 278.97 |
| v2.9 auto FP16 | 48/50 | 49/50 | 50/50 | 40.239 | 279.89 |
| v2.9 optional INT8 | 48/50 | 49/50 | 45/50 | 41.541 | 276.98 |

The FP16 decode difference is within the observed variation. The two baseline passes measured 280.57 and 277.39 tok/s. The two dynamic FP16 passes measured 278.95 and 280.84 tok/s. The final INT8 pass used a length-independent Triton kernel. At full reservation its allocated tensors totaled 18,646 MiB against 19,948 MiB for dynamic FP16 with the same test state. Both paths replayed the last prompt with the original output after shrinking. These checks do not establish accuracy at 262K. The optional INT8 path stays off by default.

For the RTX 5090 Laptop, a separate CLI Quick pass per version used stock DFlash-2, greedy decoding, seed 1512 and no prompt reuse. Both versions scored 49/50 with 50 native stops and identical output digests on all 50 cases. The paired runs measured 247.08 tok/s on 2.8 and 257.21 on 2.9. The earlier 2.8 dashboard run reached 271.79 tok/s. This workload bypasses prefix sharing and the measurements vary, so no general decode speedup is claimed.
