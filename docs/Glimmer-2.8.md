# QALT 2.8.0 · Benchmark Center

[Install QALT](GLOBAL.md) · [Quality 500 methodology](QUALITY500.md) · [한국어](../README_KO.md)

Open **Benchmark Center** in the Glimmer toolbar or go to [the local dashboard](http://127.0.0.1:8089/benchmark). On a phone, open the same path on your existing owner-only Tailscale dashboard. Closing the tab leaves the benchmark running. Reopen it to check progress.

<p>
  <img src="assets/center-live.png" width="39%" alt="Quick run on a phone layout with live progress, GPU temperature, watts, VRAM and utilization">
  <img src="assets/center-mobile-charts.png" width="39%" alt="Saved comparison of task scores and time to first token from 4K to 128K">
</p>

The left screenshot shows a development run in progress. The right screenshot uses an earlier paired run of QALT 2.7.1.dev1 and Basalt 0.12.0 to demonstrate the chart controls.

## Pick the right check

| Mode | Prompts | Use it for |
| --- | ---: | --- |
| Quick | 50 | Smoke test after a change |
| Standard | 100 | Routine checks across six task families |
| Full | 500 | Regression testing with retrieval inputs up to 128K |
| Competitive | 500 per engine | Sequential Basalt and QALT comparison on one GPU |

Quality 500 tests synthetic math, code expressions, retrieval, tool calls, JSON and conversation memory. Quick and Standard reuse the start of Full. Compare like modes and check the selected engine version before sharing a screenshot. The [previous four-slot performance results](Glimmer-2.7.md) use a different workload.

- **Windows NVFP4** supports all four modes with the stock DFlash-2 assistant. Competitive additionally requires the verified Basalt 0.12.0 executable and a matching converted model pack. Follow the [setup and validation steps](QUALITY500.md).
- **Linux INT4** supports the dashboard, saved results and the classic speed test. Quality 500 execution is currently limited to Windows NVFP4. Neither the weights nor Basalt ship with the source kit.
- **During a run** the server reserves the selected instance, rejects new inference and keeps benchmark results separate from chat statistics. Stop waits for the current step to finish. The server then restores the previous model or standby state. The KV cache may be cold.

## Read the results

Compare accuracy and natural stops separately. A complete answer can still contain a wrong value. Tap a context length to see the score, median time to first token and effective prefill throughput. Inspect the expected result and both engines’ outputs for split decisions. History groups runs by mode, suite version, model and assistant. Export a PNG for sharing, HTML for offline review or JSON for analysis.

On an RTX 5090 Laptop GPU, a **2.8.0.dev0 Quick** run scored **49/50**, with **50/50** natural stops. One JSON answer failed the value or type check. Inference took 28.98 seconds, or 48.2 seconds including setup and restoration. Decode was 264.41 tokens/s. This single run is a smoke test. It cannot establish a 500-prompt score or a speedup over another engine.

## Runtime changes

- NVFP4 prefill uses less workspace and can adjust chunk size to available GPU memory.
- Glimmer validates tool frames and tracks individual requests and finished lanes more precisely.
- Reset KV clears session prefixes in standby. Sleep and unload reset per-load performance measurements while preserving lifetime usage.

For an existing managed Windows installation, check for updates from the local dashboard, stage the official kit and restart with the same launcher. See [setup and recovery](Glimmer-2.7.md#setup-and-recovery) for rollback. Keep model files and private settings separate from the release archive.
