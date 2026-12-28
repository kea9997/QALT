# QALT 2.7.0

## Local usage and measured GPU activity

Open [Usage](http://127.0.0.1:8089/#usage). Choose today, 7 days, this month or all time.
Clients can send `X-QALT-Client: codex`, `gemini`, `hermes`, `antigravity` or `dsh`.
The label only groups counters. Untagged traffic appears under API. Earlier unclassified totals are preserved.
Local tokens include input and output. Reused input is already included. The optional cost estimate uses user-provided prices per million tokens. It cannot establish actual savings on a subscription.

For a cloud comparison, import a JSON array of daily provider totals in the browser. For example, use `[{"date":"2026-12-28","client":"gemini","input":1040,"output":207}]`.
Use a single row per local date and client. The browser stores validated counts locally. No provider credentials or conversations are needed.

On mobile, tap the performance strip. Expand **Measured GPU phases**. Windows NVFP4 reads four CUDA global timer samples through the existing pinned output transfer. Input shows the most recent measured chunk. Draft, target verification and acceptance/KV show the last completed step, shared by any participating lanes. Times include work in the measured stream interval. They are neither per-layer timings nor a full request profile. The slots view reports proposal counts and accepted tokens where available.

## Setup and recovery

On supported Windows SM120 GPU 0 systems, run `qalt-install.cmd --check` for a prerequisite check or double-click `qalt-install.cmd`. Initial setup requires Python 3.13, the pinned dependencies and approval of the model download. A free-memory check skips workers below 21 GiB. NVFP4 uses a cap of two slots below 22 GiB free and four otherwise. The allocator can reduce capacity further. Linux RTX 3090 uses one INT4 request per worker with the existing Linux launcher.

On the desktop loopback dashboard use **↻** to check for a stable release. Managed Windows launches can stage an official ZIP after digest, archive and source checks. Restart with the same launcher to activate it. Select rollback in the dashboard or use `qalt-install.cmd --rollback` to switch back. The launcher stores code side by side under `.qalt-releases` and shares the original weights, history and Python environment. A rollback switches code only. Updates requiring new external dependencies may need a fresh setup. Existing unmanaged and remote sessions cannot change the installed version. A v2.6.0 ZIP was staged in a temporary store and switched back to the original. The published ZIP includes source and launchers. Model files are downloaded separately.

## Four-slot measurements on 2026-12-28

RTX 5090 Laptop GPU, 24 GB, driver 621.47. Both engines used Muse Glimmer 1.5 30B NVFP4 Uncensored with the stock assistant, greedy generation, matching prompt ID hashes and output lengths, a 262,144-token context and cold request prefixes. [Basalt 0.11.0](https://github.com/jesdga95/basalt/releases/tag/v0.11.0) used its packaged weights, NVFP4 KV and BGEN pipes. QALT used paged KV in process. These native paths differ in transport and numerical behavior. Output text differed across engines.

Two sessions per engine, each with a warm-up and three measured trials. The files keep trial 0 from the first session and number the six measured trials 1–6. Each trial used 18 requests and 2,944 output tokens. Aggregate throughput divides those tokens by the sum of the five batch durations, then takes the median across complete trials. This includes prompt processing and scheduling.

| Workload | Basalt tok/s | QALT tok/s | Change |
|---|---:|---:|---:|
| Unequal output limits | 188.72 | 217.57 | +15.28% |
| Equal output limits | 236.62 | 255.98 | +8.18% |
| 16,206-token input first | 52.63 | 55.14 | +4.77% |
| Refill with long input | 86.23 | 93.00 | +7.85% |
| Four code edits | 360.90 | 363.27 | +0.66% |
| Overall | 150.28 | 160.67 | +6.92% |

All six overall trials favored QALT. Code edits were faster in three of six trials, within observed variation. The [2.6 control](glimmer-2.7-baseline.jsonl) reached 161.23 tok/s in one three-trial session. The 2.7 median was 0.35% lower. First-token latency favored QALT on 17/18 median requests and completion on 14/18. The slower completions were unequal positions 2 and 3, equal position 2 and the Rust edit. All 108 timed QALT hashes matched the contiguous serial control.

```powershell
python -m glimmer.bench_continuous report docs/glimmer-2.7-basalt.jsonl docs/glimmer-2.7-4slots.jsonl --serial docs/glimmer-2.7-serial.jsonl --aggregate
```

The [separate API check](glimmer-2.7-api100.jsonl) used the Korean DFlash2 assistant, four clients, temperature zero, low reasoning and the 192/256 token limits in `glimmer.fresh100`. All 100 requests produced visible text and stopped naturally in a single call. The 19 automatically scored answers matched exactly. The other 81 were checked only for completion. The same 100 output digests were observed before and after the last scheduler change.

The Linux dual RTX 3090 smoke check used isolated standby processes and the existing SM86 library. It verified discovery, API model metadata and dashboard state without evicting either production model. This is not a second throughput result.

For an idle-only endurance check, set the local API key in the process environment and run `python -m glimmer.soak --output soak24.jsonl --minutes 1440 --interval 30`. Use a new file. It skips busy or hot devices and unloaded models, checks a short arithmetic response and increases the input every twentieth probe. Probes are excluded from dashboard usage and speed history. Inspect the final summary for duration, gaps, errors, deferrals and mismatches. A run interrupted by restart or a version change is incomplete. No 24-hour result is claimed for this release.
