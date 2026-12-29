# QALT 2.9.0

[KV cache and prefix reuse](Glimmer-2.9.md) · [TokSpeed engine board](https://tokspeed.dev/#/engines) · [Aggregate export](QUALITY500.md#tokspeed-export-in-29)

[Benchmark Center](Glimmer-2.8.md) combines [Quality 500](QUALITY500.md), GPU telemetry and run history. Starting a quality run requires Windows NVFP4 and stock DFlash-2. A run temporarily reserves that instance for inference.

For follow-up requests, keep a distinct `X-QALT-Session` value per conversation. See the [session cache guide](Glimmer-2.5.md#client-setup). On supported SM120 GPUs, the NVFP4 API uses [paged KV caching and dynamic batching](Glimmer-2.4.md) to serve up to four requests at once, including eligible [tool calls and sampled chats](paired-sampling.md). Fixed seeds can yield different results than in 2.1.

[Installation](../README.md) · [한국어](../README_KO.md) · [Demo](assets/demo.mp4) · [Previous releases](https://github.com/kea9997/QALT/releases)

Extract the [v2.9.0 source kit](https://github.com/kea9997/QALT/releases/download/v2.9.0/QALT-v2.9.0.zip) in a new writable directory. The published 1.x kit does not contain the new launcher. Leave existing services on their original ports until you are ready to switch.

## Startup

- Windows requires 64-bit Python 3.13 with the py launcher, a CUDA 13 compatible driver and a supported 24 GB or larger SM120 GPU at index 0. The tested profile is the 5090 Laptop. Double-click `qalt-install.cmd` to prepare the environment, review the community NVFP4 model and stock assistant terms, and open the dashboard. Allow about 25 GB free on disk.
- `qalt-start.cmd --check` inspects the GPU and checks for the expected model files. To resume or hash-check the pinned default pair, use `qalt-start.cmd --download`. Downloads use the revisions in [download_nvfp4.py](../glimmer/download_nvfp4.py). Move an invalid local file aside before retrying. QALT preserves existing files that fail verification.
- Linux requires the [SM86 build prerequisites](../glimmer/README.md#build-and-run). Supply your own matching INT4 QAT and DFlash-2 directories via `MODEL` and `ASSISTANT`. Launch from the root after building. Run `python -m glimmer.launch --check` to inspect the hardware. The launcher selects RTX 3090 cards with at least 21 GiB free. This is an admission threshold. A long request or concurrent GPU workload can still run out of memory.
- `--device 0` limits startup to one card. `--no-browser` is useful on headless hosts. Use the lower-level [API](../glimmer/README.md#single-gpu-api) if CUDA devices are remapped. The selector uses NVIDIA ordinals with PCI bus ordering.
- The first request loads the model. Use Ctrl+C to stop the launcher and its workers. No system service is installed. If ports are occupied, use e.g. `--port 28100 --dashboard 8800`. During upgrades stop only processes you own. To roll back, stop the current launcher and use the original directory.

## Clients

The local dashboard is available without exposing a token to browser scripts. To use an API client, set a random ASCII **QALT_API_KEY** before launch. Without one the launcher generates an ephemeral secret for dashboard-only use. Keep this variable private.

```powershell
$env:QALT_API_KEY = py -3.13 -c "import secrets; print(secrets.token_urlsafe(32))"
.\qalt-install.cmd
```

| Route | Purpose |
|---|---|
| `http://127.0.0.1:18090/v1` | OpenAI-style Chat Completions base URL |
| `GET /v1/models` | Model ID and slots |
| `POST /v1/chat/completions` | JSON or SSE streaming, with tool calls |
| `GET /health` | Native model state or authenticated pool availability |
| `http://127.0.0.1:8089/benchmark` | First worker's browser test |

Use `Authorization: Bearer <your key>` for API calls. The model ID is `muse-glimmer-1.5-30b-nvfp4` on Windows or `muse-glimmer-1.5-30b-int4` on Linux. Keep the listeners on loopback. The launcher does not expose a public network endpoint.

## Dynamic batching on SM120

With a context of at least 32,768 tokens and CUDA virtual memory support, the NVFP4 backend maps global KV pages as needed. It adjusts the number of active requests to the queue and available VRAM. Secondary slots support up to 65,536 tokens each. Longer requests wait for the primary slot.

These options apply when starting the [native API](../glimmer/README.md#single-gpu-api) with `python -m glimmer.local_api`.

- `--max-batch-size` sets the upper limit to 1, 2, 3 or 4 (default 4). Use `--max-batch-size 1` or `--no-pair-decode` to run one request at a time.
- `--no-paged-kv` selects contiguous storage, which supports up to two active requests. Devices without CUDA virtual memory support use this mode automatically.
- Check `effective_settings.batch_size` for the largest decode group a request joined. The `paired` draft mode also covers groups of three and four. On the paged backend, `GET /metrics` reports active and peak slots and mapped global KV memory under `kv`.

## Multiple GPUs

On a two-card Linux launch, ports 18091 and 18092 hold the private workers and 8089 and 8090 serve their individual dashboards. Each worker has an independent KV cache. Use port 18090 for automatic routing. A warmed worker is preferred. For repeated turns, send an opaque, stable `X-QALT-Session` value to prefer the previous GPU while it is free. The pool remembers up to 256 hashed labels in memory. Without a label it chooses the least recently assigned free worker. The response includes `X-QALT-GPU`. The client must still send the conversation history.

There is one active slot per worker and room for four additional requests for up to 30 seconds. A full queue returns HTTP 429. A worker that fails health checks is skipped and can rejoin once healthy. When no workers respond the pool returns HTTP 503. If a request has been sent upstream, the gateway never replays it. Check partial streams for the final `[DONE]` event. A worker process that exits needs a restart.

To group **existing** native servers with separate GPU IDs and the same model and context, export a new `QALT_API_KEY` and set `QALT_UPSTREAM_KEY` to their shared worker key. Omit the upstream key only for trusted loopback workers configured without authentication. Use unoccupied ports and avoid routing multiple pools to the same workers.

```bash
python -m glimmer.pool --port 18090 --workers 18091 18092
```

## Measurements

[QALT 2.7 measurements and setup](Glimmer-2.7.md) cover GPU phase timing, monthly client usage, managed updates and rollback. Across six timed trials the median was 160.67 tok/s against 150.28 for Basalt 0.11.0 on the same RTX 5090 Laptop.

[QALT 2.6 results](Glimmer-2.6.md) cover 18 requests including sparse code edits. Median throughput on one RTX 5090 Laptop rose from 157.46 to 162.83 tok/s relative to 2.5 on this expanded suite. The 14-request measurements below use a different mix.

[QALT 2.5 measurements and reproduction](Glimmer-2.5.md) cover 14 requests with a four-slot limit on one RTX 5090 Laptop GPU. Over three timed passes the median queue throughput was **121.80 tok/s** versus **115.32 tok/s** for Basalt 0.11.0 (+5.63%). QALT had lower median first-token and completion times for all 14 requests. It finished sooner in 38 of the 42 individual trial pairs. The [2.4 report](Glimmer-2.4.md) covers the earlier scheduler.

In a separate [Fresh100 API check](glimmer-2.5-packed-api100.jsonl), all 100 requests returned visible text and stopped naturally. All 19 answers with an exact reference matched. The other 81 were unscored.

[QALT 2.3 with continuous batching and chunked prefill](Glimmer-2.3.md) covers four workloads with two active slots on a single RTX 5090 Laptop. The server exposes the admission order and peer decode steps in `effective_settings.batch_index` and `effective_settings.prefill_yields`.

[QALT 2.1 on one RTX 5090 Laptop](Glimmer-2.1.md) covers uncached time to first token and two simultaneous requests against Basalt 0.11.0. The results below cover the earlier 2.0 launcher and Linux pool.

The new short suite uses one warm-up plus four fixed prompts in English. Each timed request uses temperature 0, low reasoning effort and a cap of 256 generated tokens. The browser sends requests sequentially to the selected dashboard worker. Use the CLI against the pool for concurrent requests.

```bash
python -m glimmer.speedcheck --model muse-glimmer-1.5-30b-int4 --parallel 1 --out single.json
python -m glimmer.speedcheck --model muse-glimmer-1.5-30b-int4 --parallel 2 --out pair.json
```

Use the API environment from the same shell. On Windows use the virtual environment's Python and substitute the NVFP4 model ID. The CLI will not overwrite an existing report. JSON files contain timings and completion counts. The CLI adds output hashes. Neither stores prompt or answer text.

**December 27, 2026.** The 2.0 release candidate gateway was attached to two existing QALT 1.12.0 INT4 worker services on Linux with two RTX 3090s, 24 GB each, driver 595.112.07, KO-DFlash2 and 262,144 context per worker. Run order was 1, 2, 2, 1, 1, 2 concurrent requests. Each run used the same four prompts. The workers stayed warm. No cache reset occurred between runs.

| Median across three runs | Sequential | Two in flight |
|---|---:|---:|
| Wall time, seconds | 3.8241 | 1.9363 |
| End-to-end completion tokens/s | 154.81 | 300.58 |
| Median first visible text, ms | 410.1 | 393.1 |
| Natural stops, total | 12/12 | 12/12 |

[Download the six measurements](global-pool.csv). Elapsed time includes prefill, queueing, streaming and transfer. Each run produced 582–592 tokens. This small test measures concurrency, not answer accuracy, peak decode rate or long-context stability. The [recording](assets/demo.mp4) is a separate browser run from a laptop through a test relay to the existing 3090 service.

In a separate clean Windows environment, the 2.0 release candidate launcher served an existing NVFP4 target and stock assistant on a 24 GB RTX 5090 Laptop with driver 621.47. One sequential run completed four requests in 3.8058 seconds, with 165.01 completion tokens/s end to end, median first text of 312.1 ms and four natural stops. The profiles, quantization and number of repetitions differ.

### Compare local engines

Start an OpenAI-compatible streaming server on your own loopback port. Run each engine separately with matching weights, draft policy, prompt template, context, power settings, and output limits where possible. Record differences. Supply only that server's key using `--key-env`. The CLI defaults to QALT_API_KEY on port 18090 and omits credentials on other ports unless explicitly configured.

```bash
python -m glimmer.speedcheck --port 8080 --model YOUR_MODEL_ID --key-env OTHER_API_KEY --out other.json
```

The server must support the request fields, SSE with a final finish reason, and the OpenAI terminator. Missing usage is reported as null throughput. Compare wall time, first visible text, token counts, stops and output hashes before drawing conclusions. For the existing Basalt-specific evaluation see [comparison tools](../glimmer/compare_basalt.py). The short-suite figures above measure QALT only.
