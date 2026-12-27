# QALT 2.5 development · Repeated tool calls

This development build targets clients that keep the same system prompt, tool definitions and conversation history across several turns. The largest measured change was on follow-ups. The first tool call in a new session still has to process the full prompt.

## Client setup

Pass one opaque label per conversation as the HTTP header `X-QALT-Session`. Reuse it for the next turn and for tool results. Choose a fresh label for a new conversation. Keep the model, template, tool ordering and existing messages stable. An OpenAI-compatible Python client that supports custom request headers can pass this option to `chat.completions.create`.

```python
extra_headers={"X-QALT-Session": conversation_id}
```

Use printable ASCII, at most 256 characters. Duplicate labels in one request are rejected. Treat the label as a cache hint and keep authentication enabled. A client able to choose another client's label could share that namespace. The pool forwards a digest of the label. The NVFP4 worker keys its in-memory snapshots with a process-local digest. Untagged requests retain a common, separate namespace. The SM86 INT4 path does not implement these KV changes.

The NVFP4 scheduler prefers a free lane with the same session while retaining queue order. Only committed tokens qualify for reuse. Reclaiming a lane's backing pages invalidates its resident prefix. Eligible primary-lane prefixes of at least 2,048 tokens can move into the existing bounded RAM cache when switching sessions. The ordinary untagged switch threshold is 16,384. Set `QALT_HOST_PREFIX_MIB=0` to disable RAM snapshots. Cache hits depend on exact token agreement, available memory, layout and the draft window.

For long uncached input, short outputs and tool calls can make additional decode progress before prefill and between chunks. This preserves the 4,608-token prefill shape. Tool arguments are checked before they enter a stream. Checks cover common JSON types, required fields, nested arrays and objects, constants, enumerations, duplicate keys, finite numbers and closed objects. Tool providers still need their own validation for complex schemas such as references and patterns.

## Local HTTP results

One RTX 5090 Laptop GPU with 24 GB, Windows, Muse Glimmer 1.5 30B NVFP4 uncensored, KO-DFlash2, 262,144 context, 2026-12-28. The installed 2.4.0 service and an isolated development server ran separately. Each cycle used new conversation labels. Each conversation had two synthetic station lookups, each followed by a tool result and an exact platform-code check. All 56 requests in each build passed with zero retries. No external tools or live messaging clients participated.

| Sessions | Requests | Elapsed 2.4 → dev | Cached input 2.4 → dev | Median completion | p95 completion |
|---|---:|---:|---:|---:|---:|
| 2 | 24 | 17.956 → 9.099 s | 16.50% → 74.36% | 1,434 → 350 ms | 2,037 → 2,081 ms |
| 4 | 32 | 26.637 → 13.567 s | 0% → 68.08% | 3,160 → 1,037 ms | 3,922 → 4,111 ms |

For four sessions the median first call took 3.773 → 3.866 s. Subsequent requests took 2.926 → 0.693 s. Total generated tokens varied from 1,158 to 1,080 for two sessions and from 1,536 to 1,457 for four. These are application timings. The small samples give a limited view of tail latency. Cache hits are counted as cached input tokens divided by all prompt tokens.

A separate 30-second smoke test produced 76 successful requests across 16 complete conversations and a partial final cycle. All five telemetry samples showed 23,459 MiB of device-wide memory in use. The earlier server skipped telemetry on fractional GPU temperatures. A day-long stability run remains open.

[Agent measurements](glimmer-2.5-agents.jsonl) · [Benchmark](../glimmer/bench_agents.py)

## Regression checks

- The [100 API cases](glimmer-2.5-api100.jsonl) all returned visible answers and stopped naturally. All 19 cases with a reference answer passed. All 100 recorded response digests matched the [2.4 measurements](glimmer-2.4-api100.jsonl). The other 81 cases have no automatic correctness score.
- Seven streaming case pairs matched their serial controls, including tools, sampling, mixed requests, follow-ups and long input.
- A 3,314-token identical prompt sent as A, B, A, untagged and A after clearing the cache reused 0, 0, 3,313, 0 and 0 tokens respectively. All five responses produced the requested word.
- The paged rerun reproduced the [2.4 records](glimmer-2.4-paged.jsonl) exactly and matched the saved contiguous control on 19 exact answers, four retrievals and two replays. All four retrievals also matched after releasing the secondary rings, mapping and releasing the full 936 MiB primary KV arena, then rerunning the inputs. The longest retrieval used 16,495 tokens. The longest prompt in the full quality run used 16,554.

## Fixed-output scheduling

The [2.4 protocol](Glimmer-2.4.md) uses stock DFlash 2 and a fixed total of 1,920 output tokens across 14 requests per pass, without prompt reuse. Only the development engine was rerun. Basalt 0.11.0 and contiguous serial measurements come from the same day's 2.4 data. The table gives the median rate of three complete passes after a warm-up, including input processing and queue time. The last column counts requests with lower median completion time than the saved Basalt measurement.

| Slot limit | Basalt 0.11.0 | QALT 2.4 | Development | Earlier completion |
|---|---:|---:|---:|---:|
| [2](glimmer-2.5-2slots.jsonl) | 98.13 tok/s | 109.94 tok/s | 110.74 tok/s | 14/14 |
| [4](glimmer-2.5-4slots.jsonl) | 114.06 tok/s | 124.01 tok/s | 123.59 tok/s | 11/14 |

All 84 timed outputs matched the serial token digests. Median time to first model token was lower than the stored Basalt measurement for 14/14 at both slot limits. Power and thermal variation can move small differences.

With four slots and the 16,206-token input third, the second request's 64-token completion moved from 4.250 to **0.458 s**. The short request finished before all four slots filled, so the peak dropped to three. The long request's first token moved from 3.554 to 3.769 s and its completion from 5.568 to 5.645 s. The remaining slower completions versus Basalt are the second requests in the unequal and equal batches, and the long third request.

## Reproduction

Set `QALT_API_KEY` for an authenticated local server. Start with an empty prefix cache and use a new output filename on every run. The agent benchmark only contacts localhost. The optional soak stops starting new stages at its deadline and lets the last submitted stage finish.

```powershell
python -m glimmer.bench_agents --port 18090 --sessions 2 --repeat 3 --metrics --output two.jsonl
python -m glimmer.bench_agents --port 18090 --sessions 4 --repeat 2 --metrics --output four.jsonl
python -m glimmer.bench_agents --port 18090 --sessions 4 --minutes 0.5 --metrics --output smoke.jsonl
python -m glimmer.bench_continuous report docs/glimmer-2.5-2slots.jsonl --aggregate
python -m glimmer.bench_continuous report docs/glimmer-2.5-4slots.jsonl --aggregate
python -m glimmer.bench_kv_quality --mode paged --stress-remap --date 2026-12-28 --output paged.jsonl
python -m glimmer.bench_kv_quality report docs/glimmer-2.4-flat.jsonl paged.jsonl
```

Before a release, repeat the cold-call tests, integrate session labels in real clients and run the sustained test on a dedicated GPU. The maximum supported duration is 1,440 minutes.
