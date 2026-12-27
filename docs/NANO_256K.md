# Mistral Nano 95B · 256K on two RTX 3090s

[Interactive chart](https://kea9997.github.io/QALT/?suite=256k#results) · [Per-run data and prompts](nano-256k.json) · [Setup and weights](../nano/README.md#reproduce-the-benchmark-model) · [한국어 요약](../REFERENCE_KO.md#벤치마크)

QALT Native averaged **195.4 tok/s** across 12 completed requests. With 16,384 tokens of CUDA source as input, it processed **4,159.0 tok/s** and generated **169.2 tok/s**. The 256K setting reserves room for input and output together. Each workload below uses a different part of that window.

**2026-12-20 · Linux · 2 × RTX 3090 24 GB at 300 W each · SM86 · IQ3_XXS + MTP.** Both builds used the same NemoChonk-Nano-95B-A7B-Preview-Uncensored weights and greedy decoding. [The change from 25dbdd0 to 8eb65f7](https://github.com/kea9997/QALT/compare/25dbdd0...8eb65f7) stages expert weights in registers and tries a smaller draft projection first. The target still verifies each proposal over the full vocabulary.

## Completed requests

Each row shows one completion per build. Decode speed excludes the first token and includes reasoning tokens. Input and output counts match across builds. The fastest request produced CSV at **219.3 tok/s**.

| Task | Input | Output | Previous tok/s | Updated tok/s |
|---|---:|---:|---:|---:|
| Merge sorted lists | 49 | 279 | 203.2 | 207.7 |
| Explain GPU splits | 63 | 394 | 174.8 | 175.3 |
| Powers in JSON | 51 | 692 | 207.7 | 215.9 |
| Book dataclass | 54 | 352 | 198.3 | 200.8 |
| CSV multiples | 60 | 290 | 208.9 | 219.3 |
| FastAPI startup | 56 | 286 | 178.7 | 179.8 |
| Pytest suite | 74 | 251 | 192.1 | 194.4 |
| Dates in JSON | 47 | 437 | 204.6 | 212.4 |
| Flatten a dict | 53 | 401 | 198.5 | 201.2 |
| CSV aggregation | 62 | 662 | 178.0 | 178.6 |
| Review plan | 60 | 761 | 185.1 | 187.2 |
| Streaming diagnosis | 48 | 516 | 171.7 | 172.2 |

The mean gives each request equal weight. It rose from 191.8 to 195.4 tok/s (+1.9%). Pooling the generated tokens and decode time gives 189.9 and 193.0 tok/s. Six of the twelve updated runs exceeded 200 tok/s. The first eight tasks were used for tuning and averaged 200.7 tok/s. The remaining four averaged 184.8 tok/s.

Inputs ranged from 47 to 74 tokens and responses from 251 to 761 tokens. The first eight requests had a reasoning budget of 96 tokens and an output cap of 448. The other four used 256 and 576. Three tasks hit the cap (powers, CSV aggregation and review plan). Both builds reran those tasks with a 1,536-token cap. Only complete responses count here. All 12 pairs matched token for token. This checks output stability on these prompts. General coding accuracy requires a separate evaluation.

MTP accepted 2,333 of 2,976 proposals before and 2,336 of 2,973 after. Excluding five predictable reasoning boundaries from each build leaves 78.526% and 78.538%. The new path can reduce draft work even when prediction accuracy barely changes.

## CUDA source by input length

Each run used the same code prompt for both builds at that length, zero cached input tokens and 128 forced output tokens. Prefill divides input tokens by time to first token. Decode divides the remaining 127 tokens by decode time. The table shows the median for each metric in tok/s.

| Input | Runs per build | Previous prefill | Updated prefill | Previous decode | Updated decode |
|---:|---:|---:|---:|---:|---:|
| 512 | 1 | 2,276.4 | 2,651.5 | 168.8 | 168.3 |
| 4,096 | 3 | 3,997.3 | 4,057.2 | 183.5 | 183.2 |
| 16,384 | 2 | 4,127.8 | 4,159.0 | 169.6 | 169.2 |
| 32,768 | 1 | 3,976.1 | 3,946.9 | 168.5 | 168.1 |
| 262,016 | 1 | 2,777.8 | 2,620.0 | 126.0 | 125.4 |

The last row fills all 262,144 positions. Its baseline comes from an earlier session on the same host. Prefill fell 5.7% in that comparison. The small run counts and variation in GPU clocks limit conclusions about speed differences. The 4K row uses the first three trials per build and excludes two follow-up trials after the full window.

## Live Hermes check

With 261,632 input tokens and 512 tokens reserved for output, both servers retrieved a code embedded in repeated text, then answered a follow-up. The updated server recorded **3,164.7 tok/s prefill** and **129.3 tok/s decode** over a 53-token response. It took **83.26 s** overall, compared with 83.44 s before. Each server ran this check once with High reasoning and no prefix reuse. Both rejected an input of 262,145 tokens.

## Reading the data

The [JSON](nano-256k.json) lists the previous build first in each pair. For the engine runs, `pp` measures prefill, `tg` measures decode and `output_token_sha256` identifies the generated token sequence. The 12 prompts are included. The [v1.4.0 comparison](NANO_COMPARE.md) uses a different 128K build and separate reference engines.

## 한국어

RTX 3090 두 장에서 문맥을 256K로 설정했습니다. 12개 요청을 끝까지 생성한 평균은 **195.4 tok/s**, 가장 빨랐던 CSV 생성은 **219.3 tok/s**였습니다. 입력 16K의 CUDA 코드 시험에서는 프리필 **4,159.0 tok/s**, 생성 **169.2 tok/s**를 기록했습니다. 262,016토큰을 입력해 문맥을 모두 사용했을 때는 프리필이 이전 기록보다 5.7% 낮았습니다. 위 표는 요청별 결과와 입력 길이별 속도를 구분해 보여 줍니다.
