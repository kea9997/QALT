# Concurrent sampling and tool calls

QALT 2.2 extends the [2.1.0 scheduler](Glimmer-2.1.md). Two independent OpenAI chat requests can share the NVFP4 target pass. Tools are returned to the client for validation and execution by the calling application. QALT does not run them.

## Behavior

With a loaded SM120 model and grouped DFlash 2 CUDA graphs, the API waits up to 8 ms for a second eligible request. Prefills are sequential. Each request owns eight verification rows, its own KV state, sampling settings, recent tokens, stop logic and tool schema. The remaining request returns to the full tree when its peer finishes. Short responses can finish early. Tool recovery that could reuse GPU buffers waits until both decodes finish.

The GPU draw depends on the seed and logical prediction position. The repetition window follows the actual speculative branch. Fixed seeds may produce different text from 2.1.0. Identical output across hardware, builds or all prompts is not guaranteed.

Check `effective_settings.draft_mode` for `paired`. Streaming clients can request the final usage event with `stream_options.include_usage=true`. Use `--no-pair-decode` to disable pairing. Images, explicit stop sequences, draft mode off, top-k above 256, numeric constraints, selective prefill, a reusable prefix of at least 2,048 tokens or insufficient room keep requests on the ordinary queue. The secondary slot holds 8,192 to 65,536 tokens depending on free VRAM. Text-only tool results and multi-turn histories are eligible.

## Local measurements

RTX 5090 Laptop 24 GB, Muse Glimmer 1.5 30B NVFP4, KO DFlash 2, context 262,144, low reasoning effort. Times cover both HTTP requests on this build. Each row uses the median of three runs after one warm-up, alternating serial and concurrent order. The test resets KV before each individual control and each concurrent pair outside the timed region.

| Two requests | Serial | Concurrent | Throughput gain |
| --- | ---: | ---: | ---: |
| Two samplers | 3.659 s | 2.917 s | 25.5% |
| Two different tools | 0.831 s | 0.789 s | 5.2% |
| Sampler and tool | 2.881 s | 2.751 s | 4.7% |
| Greedy then sampler | 2.955 s | 2.728 s | 8.3% |
| Sampler then greedy | 2.972 s | 2.727 s | 9.0% |

In the mixed pair, the tool response arrived after a median 0.617 s. An isolated request for that tool took about 0.4 s. Pairing improves total throughput and can increase individual latency. These are synthetic cases with short tool calls. The small timing differences can vary with system load.

All 56 paired responses matched their serial controls by decoded content, reasoning, normalized tool calls and completion count. This includes warm-ups, six streaming pairs, a tool follow-up and a separate 5,663-token retrieval per lane. The benchmark checks the expected tool names and arguments and never executes a tool. Answer quality requires a separate evaluation.

[Measurement records](glimmer-2.2.jsonl) include per-request durations from the HTTP send to response parsing. The pair totals include connection setup and scheduling, so they can differ from the per-request durations. Trial zero is the warm-up or a single consistency check. Digests cover the decoded fields and exclude random call identifiers.

## Reproduce

Use a dedicated local server and configure the same QALT_API_KEY for both terminals. The reset option clears the benchmark server's KV cache. Keep it off a shared server.

```powershell
python -m glimmer.local_api --backend nvfp4 --ctx 262144 --assistant ko --port 28778 --dashboard-port 28779 --preload --no-smart-unload --no-warm-sleep
```

```powershell
python -m glimmer.bench_pair_api --reset-dashboard-port 28779 --repeat 3 sampling tools mixed greedy-sampled sampled-greedy
python -m glimmer.bench_pair_api --reset-dashboard-port 28779 --stream --repeat 0 tools sampling mixed greedy-sampled sampled-greedy followup
python -m glimmer.bench_pair_api --reset-dashboard-port 28779 --repeat 0 followup long
```
