# QALT Quality Benchmark 500

Quality 500 checks specific behaviors of Muse Glimmer 1.5 with the native NVFP4 engines. The synthetic Korean and English questions use fixed templates and seeded values. Use the scores to track regressions within this suite. General reasoning, creative writing, arbitrary code generation and live agent reliability require separate evaluations.

| Mode | Requests per engine | Purpose |
|---|---:|---|
| Quick | 50 | Smoke test after an edit |
| Standard | 100 | Routine check across six task types |
| Full | 500 | Single-engine regression including 4K through 128K retrieval |
| Competitive | 500 | Sequential Basalt and QALT runs on one GPU |

Quick and Standard are exact prefixes of Full with 4K retrieval only. A full report also scores both subsets. They overlap, so do not add their counts or treat them as independent trials. The older 19 exact checks and 100 completion checks remain separate.

## Benchmark Center in the Glimmer console

Open **Benchmark Center** in the toolbar or visit [the local dashboard](http://127.0.0.1:8089/benchmark). On a phone use the same path on your existing owner-only Tailscale dashboard. The older short speed check remains at `/benchmark/speed`.

- Pick a mode, then confirm the GPU reservation. While a run owns the GPU, chat and inference on this instance are unavailable. Closing the tab leaves the run active. Stop waits for the current GPU step or prompt. The server restores the previous model or standby state and keeps production measurements separate. The conversation KV cache may be cold afterward.
- Windows NVFP4 runs require the stock `Muse-Glimmer-1.5-30B-NVFP4-assistant` beside the model. Competitive also checks the SHA-256 of the Basalt 0.12.0 executable in `downloads/basalt012/dist/basalt-v0.12.0-windows-x64/bin` and uses `downloads/basalt010/bzz.basalt`. Verify the converted weights as described below before use. No models or binaries are downloaded by the dashboard.
- Compare per-task accuracy, speed, native stops and first-token latency. Effective prefill divides all input tokens by summed TTFT, which includes overhead. Decode excludes the first token. The G16 estimates exclude loading. Live ETA uses completed work with extra weight for long prompts. GPU readings cover the session, including loading. Historical CLI results can lack sensor readings.
- Inspect misses and split decisions against the expected answer. History plots up to ten completed runs of a given mode, suite version, model and assistant. Check hardware, dates and configuration before attributing changes to the engine. JSON includes synthetic tasks and model replies. HTML is an offline report. PNG shares a summary without prompts.
- Local history lives under `~/.qalt/benchmarks` (override with `QALT_BENCH_DIR`). Partial runs keep their progress but never count as completed results. To import trusted CLI output with regrading, call `glimmer.bench_center.import_run(Path(directory), Path(model))` before starting the dashboard. The browser cannot supply a local path or custom executable.

## Run from the repository root

The CLI loads the model directly. Free the GPU first. Use the same original NVFP4 checkpoint, stock DFlash-2 assistant and tokenizer for both engines. Follow [the conversion and verification instructions](G16.md) to create the matching Basalt pack. Verify its tensor contents independently before comparing. A matching file name or a token digest alone does not establish weight identity.

```powershell
$python = ".venv\Scripts\python.exe"
$prefix = "models\Muse-Glimmer-1.5-30B-NVFP4"
$shared = @("--model","$prefix-Uncensored","--assistant","$prefix-assistant","--date","2026-12-29","--seed","1512")
$dest = "downloads\quality500"
& $python -m glimmer.quality500 check @shared --directory "$dest\preflight"
& $python -m glimmer.quality500 qalt @shared --mode quick --directory "$dest\quick"
& $python -m glimmer.quality500 qalt @shared --mode standard --directory "$dest\standard"
& $python -m glimmer.quality500 qalt @shared --mode full --directory "$dest\full"
```

Pick the run you need. `check` renders and verifies the cases without GPU inference. For a head-to-head run, the following single command runs both engines sequentially and generates the reports. Use a fresh directory for each comparison. The version argument is a user-provided label. Check it against the actual release and archive digest.

```powershell
$native = @("--exe","downloads\basalt012\dist\basalt-v0.12.0-windows-x64\bin\basalt.exe",
            "--pack","downloads\basalt010\bzz.basalt","--basalt-version","0.12.0")
& $python -m glimmer.quality500 competitive @shared @native --directory "$dest\match"
& $python -m glimmer.quality500 report --model "$prefix-Uncensored" --directory "$dest\match"
```

The second command regenerates reports without running inference. For individually scheduled comparisons, run `basalt` and `qalt` into the same directory with matching mode, date, and seed. The CLI preserves existing per-engine JSONL files. If interrupted, retain the partial files for diagnostics and rerun in a new directory. Incomplete competitive results are rejected.

## Scoring contract

Every pass needs a native stop token and a correct public answer or call. Report the native stop count separately. No answer repairs, extra completions, retries or manual score adjustments are performed.

| Group | Full | Required result |
|---|---:|---|
| Arithmetic and logic | 100 | A single integer. Leading zeroes and an explicit sign are accepted. |
| Python expressions | 100 | A single `f(x, y)` with one return expression must produce exact integers on all 20 signed input pairs. |
| Retrieval | 100 | Exact digits for a requested field, or `MISSING` for an absent key. |
| Function calls | 100 | Exactly one declared call with the expected function and typed arguments, with no accompanying answer. |
| Structured output | 50 | A JSON object with the expected values, nesting, key set, types and array order. Duplicate keys and Markdown wrappers fail. |
| Dialogue | 50 | Recall the original or updated value from the supplied conversation. |

The expression grader parses a bounded Python AST and interprets its allowlist. It never executes arbitrary generated Python. Limits include 2,048 characters, 96 AST nodes, 32-bit literals, 128-bit intermediate results and exponents from 0 through 8. Eligible functions use integer arithmetic, comparisons, conditionals, Boolean operations and `abs`, `min`, `max` or `int`. Unsupported syntax counts as a miss. This measures a small programming subset.

Retrieval targets are 60 × 4K, 24 × 8K, 10 × 16K, 3 × 32K, 2 × 64K and 1 × 128K. Complete rows keep rendered lengths close to each target. The generator checks the requested value against the included text. Treat the longest cases as probes with very small samples.

Both engines use the same Glimmer template and tool parser. The parser maps supported ATEM addresses to declared names and decodes schema-typed arguments. No external function is executed. Dialogues replay fixed histories with reuse off, so they test prompt recall. For actual cache isolation and concurrent requests use `glimmer.bench_kv_quality` and `glimmer.bench_agents` separately.

## Interpreting timing and results

Both engines use greedy decoding, low reasoning effort, a 262,144-token context limit, one resident request at a time, a 16-position speculative window and one warm-up. Output caps are 384 tokens for code, 320 for calls, 192 for retrieval and 256 otherwise. QALT uses paged KV and disables answer-budget intervention and number grammar. Basalt uses NVFP4 KV and a separate one-token request to clear its live prefix outside each timing interval. Any reported reuse in a measured Basalt generation aborts the run.

The report compares identical ordered prompt token digests, case definitions including expected values, output caps and configuration. It rejects missing, duplicate, reordered and incompatible rows. Each engine runs once. The main time metric sums request durations including prompt processing and generation. It excludes model loading, tokenization, warm-up, cache resets and scoring. Basalt includes native pipe transport and QALT runs in process. TTFT uses the first observed output token, including reasoning. In-process notifications may contain a group of tokens. Different output lengths, kernel choices, thermals and run order can affect latency.

Open `report.html` offline to filter disagreements and inspect the public outputs. `summary.json` stores aggregate metrics and per-case miss categories. `report.md` provides a compact text view. Raw JSONL files contain public answers, parsed call arguments and token digests. No private reasoning text is saved. Validate the harness with `python -m unittest tests.test_glimmer_quality500`.

## TokSpeed export in 2.9

In Benchmark Center select a completed result and choose **TokSpeed**. Review the fields, then save the aggregate JSON or open a private preview on TokSpeed. The direct link uses a URL fragment and requires the matching TokSpeed site update. Browser history and extensions may see this link. Each publication needs an explicit choice on TokSpeed. The regular JSON and HTML contain per-question details and should stay local.

For offline conversion, run either command from the repository root. Use a new output filename.

```sh
python -m glimmer.tokspeed path/to/details.json report.tokspeed.json
python -m glimmer.tokspeed path/to/bench-sm86-kv.jsonl sm86.tokspeed.json
```

The exporter reads a sibling samples.json for the GPU when available. It leaves unmatched or missing hardware unknown. Confirm the original device in TokSpeed before ranking. Use the TokSpeed engine page to import multiple reports. No model load, inference or outbound HTTP is required to create the file.

The tokspeed-engine/1 allowlist contains a fixed model and assistant profile, Quality 500 version, mode, GPU label and source, configured date, seed, context, slot and decoding settings, engine versions and aggregate results. It excludes prompts, answers, calls, paths, local run IDs, raw telemetry and machine names. Quick, Standard, Full and Competitive are separate groups. The SM86 importer accepts single-round complete INT4 runs with static or automatic KV, ignores prefix replays and excludes experimental INT8. It uses engine decode timing and prefill as a first-token proxy, so it has its own profile.
