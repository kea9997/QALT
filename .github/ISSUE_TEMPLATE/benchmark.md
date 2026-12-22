---
name: Hardware benchmark
about: Share a reproducible result from your machine
title: "[Benchmark] GPU / model / input length"
---

## Setup

- QALT commit or release, OS, CUDA and driver
- GPUs, interconnect and power limits
- CPU, RAM and storage
- Model, quantization, draft head and launch flags

## Measurement

| Input tokens | Generated tokens | Prefill (tok/s) | Decode (tok/s) | Runs |
|---:|---:|---:|---:|---:|
| | | | | |

- Prompt cache, warm-up and sampling settings
- How to repeat the test, including the command or a public prompt
- What worked or failed, including any quality checks

For Glimmer, include the laptop or desktop GPU model, VRAM, power mode, output limit and whether a final answer appeared. See the [100-prompt test](https://github.com/kea9997/QALT/blob/main/docs/G16.md#run-the-100-prompt-suite). A single reproducible prompt is welcome too.

For the Nano suite, attach the result JSON if possible. Remove personal paths, tokens, private prompts and secrets.
