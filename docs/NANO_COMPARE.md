# QALT Nano v1.4.0 · two RTX 3090s

[256K results](NANO_256K.md) · [Interactive 128K results](https://kea9997.github.io/QALT/?suite=legacy#results) · [한국어](../README_KO.md) · [Nano setup](../nano/README.md#build-and-run)

**At 16,384 input tokens**, QALT with MTP generated **144.68 tok/s** on this host. Plain QALT generated **125.26 tok/s** and the local llama.cpp reference generated **76.82 tok/s**. Plain QALT recorded the highest prefill throughput at every tested length.

**16,384토큰 입력**에서 생성 속도는 QALT + MTP가 가장 빨랐고, 프리필은 MTP를 끈 QALT가 가장 빨랐습니다. 동일한 입력 토큰과 가중치를 사용했습니다. 아래 표는 처리량 비교이며 답변의 정확도나 실제 작업 완료 시간은 별도로 평가해야 합니다.

## Measurements

Each cell shows **prefill / decode** in tokens per second. The first three rows report medians of three runs after one warm-up. The final row is a single run per configuration. Read the [raw llama.cpp](../nano/compare/llama.json), [QALT](../nano/compare/qalt.json) and [QALT + MTP](../nano/compare/mtp.json) data, including individual rates and input token hashes.

| Input tokens | llama.cpp · local build | QALT · plain | QALT + MTP |
|---:|---:|---:|---:|
| 512 | 1,396.82 / 82.12 | 2,383.27 / 138.96 | 2,381.71 / 157.27 |
| 4,096 | 1,579.06 / 78.38 | 3,283.29 / 128.66 | 3,120.45 / 169.27 |
| 16,384 | 1,557.12 / 76.82 | 3,402.53 / 125.26 | 3,266.96 / 144.68 |
| 130,944 | 1,209.55 / 67.77 | 2,831.33 / 107.77 | 2,794.47 / 145.30 |

## Scope

- Linux, Ryzen 9 5950X, 128 GB system RAM, two RTX 3090 cards with 24 GB each. One engine at a time, one request at a time.
- Same 40,598,237,632-byte NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS GGUF, context 131,072. Only the MTP configuration loads the matching draft head. The plain columns compare both engines without a drafter.
- Each run uses the same explicit Tekken token IDs derived from CUDA source in this checkout. Each configuration warms up once at 1,024 tokens. Greedy decoding continues for 128 tokens even past EOS, with prefix reuse off. The earlier [Wave 4 code lookup](../nano/README.md#controlled-ab-results) ended naturally after 34 tokens and used different inputs.
- These are internal rates. QALT uses the interval to the first token for prefill and times the next 127 output tokens for decode. llama.cpp reports prompt and prediction rates via its native timings. Boundaries may differ slightly. Loading, tokenization, HTTP transport and client-side work are excluded.
- The reference was a locally modified llama.cpp CUDA build reporting `1.2.0-dev` and `8f3abef`, launched with local kernel extensions disabled via `QALT_DISABLE_CUDA=1`. It used full GPU placement, layer split 39,43, FP16 KV, flash attention, batch 1024, microbatch 512 and 12 CPU threads. The figures describe this configuration only. Other builds and prompt distributions can differ.

## Repeat on your machine

Start in the checkout with the model variables from the [launcher guide](../nano/README.md#one-command-launcher). Build once with `bash nano/start.sh --build-only`. Keep the same GPUs available to both engines. A compatible llama.cpp build with NemoChonk support is required separately.

```bash
source nano/.venv/bin/activate
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
# First terminal, with the CUDA toolkit and llama-server on PATH
QALT_DISABLE_CUDA=1 llama-server -m "$NANO_MODEL_PATH" --host 127.0.0.1 --port 18196 \
  -c 131072 -np 1 -ngl all -fit off -sm layer -ts 39,43 -fa on \
  -ctk f16 -ctv f16 -b 1024 -ub 512 -t 12
```

In a second terminal with the same environment, run the reference. Stop llama-server before running the two QALT commands. Use fresh result filenames. Omit `--long` from all three commands for the shorter suite.

```bash
python nano/compare.py llama reference.json --long
# Stop llama-server and wait for both GPUs to become available.
python nano/compare.py qalt plain.json --long
python nano/compare.py mtp speculative.json --long
```

For a repeatable performance check, capture a baseline on your own machine, rebuild after a change, and rerun the same command with a new filename. The checker rejects mismatched prompts or settings and exits with a failure if a median drops by more than the selected fraction. Single-run results are sensitive to system load. Use the short suite for routine checks and confirm any regression with repeated measurements.

```bash
python nano/regression.py before.json after.json --tolerance 0.05
```
