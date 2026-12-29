# QALT · 내 GPU로 실행하는 로컬 AI

[English](README.md) · [日本語](docs/START_JA.md) · [简体中文](docs/START_ZH.md) · [상세 설정과 이전 측정 결과](REFERENCE_KO.md) · [MIT](LICENSE)

**24GB GPU 한 장으로 Muse Glimmer 1.5 30B를 실행하세요.** QALT 2.9는 반복 입력을 재사용하고 RTX 3090의 KV 메모리를 필요에 따라 늘립니다. TokSpeed에서 버전별 성능도 비교할 수 있습니다.

[![QALT 통합 콘솔](docs/assets/flow.png)](docs/Glimmer-2.7.md)

[**v2.9.0 다운로드**](https://github.com/kea9997/QALT/releases/download/v2.9.0/QALT-v2.9.0.zip) · [30초 시연 영상](docs/assets/demo.mp4) · [GPU 실측 공유](https://github.com/kea9997/QALT/issues/new?template=benchmark.md) · [GitHub에서 스타 주기](https://github.com/kea9997/QALT)

## 2.9 · 반복 입력 가속과 TokSpeed 연동

- **첫 토큰 대기 시간** — 8,192토큰을 공유하는 요청 5건 중 뒤의 3건에서 중앙값이 RTX 5090 Laptop은 2.55초에서 1.09초로, RTX 3090은 4.92초에서 1.79초로 줄었습니다. 처음 두 요청은 더 오래 걸릴 수 있습니다.
- **메모리 절약** — RTX 3090 단일 GPU INT4 테스트에서 초기 할당량이 3,120MiB 줄었습니다. 기본값은 동적 FP16입니다. 실험용 INT8은 출력이 달라질 수 있어 직접 켜야 합니다. [실측 조건과 한계](docs/Glimmer-2.9.md)
- **[TokSpeed 엔진 비교](https://tokspeed.dev/#/engines)** — 벤치마크 센터에서 TokSpeed를 눌러 같은 조건의 기록을 비교하고 이미지로 저장하세요. 질문과 답변은 제외되며 공개 여부는 직접 선택합니다. [내보내기 안내](docs/QUALITY500.md#tokspeed-export-in-29)

![RTX 5090 Laptop 버전별 Quick 결과](docs/assets/tokspeed-ko.png)

개발판과 이전 버전을 각각 한 번씩 측정한 예시입니다. 두 버전 모두 49/50이며 디코드 속도는 부하에 따라 달라집니다. QALT와 TokSpeed의 개발자는 같습니다.

## 벤치마크 센터

Glimmer 콘솔에서 [Benchmark Center](docs/Glimmer-2.8.md)를 열면 휴대폰에서도 진행률과 GPU 전력·온도·메모리를 볼 수 있습니다. 오답을 열어 기대값과 실제 답변을 비교하고 PNG·HTML·JSON으로 저장하세요. 측정 기록과 일반 채팅 통계는 따로 관리합니다.

**Windows NVFP4**에서 [Quality 500](docs/QUALITY500.md)을 50·100·500문항으로 실행할 수 있습니다. Competitive는 별도로 준비한 Basalt 0.12.0과 동일 모델 팩을 사용해 두 엔진에 같은 입력을 순서대로 보냅니다. Linux INT4에서는 대시보드와 저장된 결과 조회를 지원합니다. 기존 속도 검사는 `/benchmark/speed`에서 이용하세요.

[모바일 실시간 화면](docs/assets/center-live.png) · [입력 길이별 비교](docs/assets/center-mobile-charts.png) · [측정 조건과 제약](docs/Glimmer-2.8.md)

## 2.7 · GPU 실측과 앱별 사용량

[통합 콘솔](docs/Glimmer-2.7.md)에서 NVFP4 입력 처리, 초안, 검증, KV 갱신 시간과 슬롯별 수락 수를 확인하세요. 앱별 로컬 사용량을 월별로 집계하고 클라우드 사용량 파일과 비교할 수 있습니다. 사용자가 입력한 단가로 계산한 금액은 추정치입니다. Windows 관리형 설치는 업데이트와 이전 버전 복구를 지원합니다.

| RTX 5090 Laptop · 최대 4슬롯 | Basalt 0.11.0 | QALT 2.7 | 차이 |
|---|---:|---:|---:|
| 출력 길이가 다른 요청 | 188.72 | 217.57 | +15.28% |
| 16K 입력과 짧은 요청 | 52.63 | 55.14 | +4.77% |
| 전체 18건 | 150.28 | **160.67 tok/s** | **+6.92%** |

입력과 대기를 포함한 6회 중앙값입니다. 코드 편집은 +0.66%로 측정 편차 범위였고, 전체 처리량은 별도 측정한 2.6보다 0.35% 낮았습니다. [API 검사](docs/glimmer-2.7-api100.jsonl)에서 정답 대조 19/19, 답변 표시와 자연 종료 100/100을 확인했습니다. [측정 조건과 재현 방법](docs/Glimmer-2.7.md)

## 2.5 · 여러 대화와 도구 호출 처리

같은 대화에 `X-QALT-Session` 헤더를 유지하면 도구 호출 후에도 이전 입력의 캐시를 재사용합니다. 도구 인자는 스트리밍 전에 검사합니다. SM120 NVFP4에서는 최대 네 요청의 어텐션 연산을 묶고, 대화별 KV 캐시를 분리합니다. [클라이언트 설정과 제한 사항](docs/Glimmer-2.5.md#client-setup)

Windows의 RTX 5090 Laptop GPU 한 장에서 동시 요청 상한을 4건으로 두고 예열 후 같은 14건을 세 번씩 측정했습니다. **14건 모두 첫 토큰과 완료 시간의 중앙값이 Basalt 0.11.0보다 짧았습니다.**

| 4슬롯 대기열 | Basalt 0.11.0 | QALT 2.5 |
|---|---:|---:|
| 입력 처리를 포함한 전체 처리량 | 115.32 tok/s | **121.80 tok/s** |
| 1,920토큰 생성에 걸린 시간 | 16.65초 | **15.76초** |

개별 측정 42건 중 첫 토큰은 41건, 완료 시간은 38건에서 QALT가 빨랐습니다. 첫 토큰 중앙값의 최소 차이는 8ms였습니다. 측정에는 대기 시간이 포함됩니다. Basalt는 파이프 통신을 포함했고 QALT는 프로세스 내부에서 측정했습니다. [측정 조건과 원자료](docs/Glimmer-2.5.md#packed-attention-and-four-slot-retest)

KO DFlash 2를 사용한 별도 [Fresh100 검사](docs/glimmer-2.5-packed-api100.jsonl)에서는 100건 모두 본문을 반환하고 자연 종료했습니다. 정답이 있는 **19건 모두 일치**했고 나머지 81건은 채점하지 않았습니다.

## 2.4 · [페이지 단위 KV 캐시와 동적 배치](docs/Glimmer-2.4.md)

**메모리와 설정** · 지원하는 NVFP4 기기에서 컨텍스트를 32,768토큰 이상으로 설정하면 페이지 단위 할당이 자동으로 켜집니다. 이 GPU에서 전역 KV 캐시에만 처음 8,192토큰에 52MiB, 262,144토큰 전체에 936MiB를 할당했습니다. 서버는 시작할 때 전체 컨텍스트에 필요한 메모리를 확인합니다.

- `python -m glimmer.local_api`의 `--max-batch-size`로 동시 요청 상한을 1~4건으로 설정합니다. 기본값은 4이며 1로 설정하면 한 번에 한 요청씩 처리합니다.
- `--no-paged-kv`를 지정하면 연속 메모리를 사용하고 동시 요청을 최대 2건으로 제한합니다. CUDA 가상 메모리를 지원하지 않는 기기에도 이 방식이 자동으로 적용됩니다.

## 2.3 · 연속 배칭과 프리필 분할

긴 입력을 읽는 중에도 다른 대화의 답변을 생성합니다. 16,206토큰 입력과 짧은 요청을 함께 보낸 실험에서 짧은 요청의 첫 모델 토큰은 QALT에서 **0.059초**, Basalt에서 3.540초에 나왔습니다. 짧은 답변을 끝까지 받는 데는 각각 4.562초와 4.700초가 걸렸습니다.

| 요청 구성 | Basalt 0.11.0 | QALT 2.3 | 처리량 증가 |
|---|---:|---:|---:|
| 출력 길이가 다른 4건 | 143.78 tok/s | **165.18 tok/s** | +14.9% |
| 각각 128토큰을 생성하는 4건 | 162.28 tok/s | **191.85 tok/s** | +18.2% |
| 긴 입력 다음에 짧은 요청 | 53.20 tok/s | **54.59 tok/s** | +2.6% |
| 4건 중 세 번째에 긴 입력 | 76.15 tok/s | **83.53 tok/s** | +9.7% |

입력 처리와 대기를 포함한 합산 처리량입니다. RTX 5090 Laptop 한 장에서 동일한 NVFP4 가중치, 기본 Meta DFlash 2, 그리디 설정, 입력 토큰과 출력량으로 예열 후 3회 측정한 중앙값입니다. 두 엔진 모두 슬롯 2개를 사용했습니다. Basalt는 파이프 통신을 포함했고 QALT는 프로세스 내부에서 측정했습니다. 일부 개별 요청은 더 오래 걸릴 수 있습니다. [측정 조건과 재현 방법](docs/Glimmer-2.3.md) · [측정 원자료](docs/glimmer-2.3.jsonl)

## 2.2 · 도구 호출과 샘플링 동시 처리

RTX 5090 Laptop 한 장에서 샘플링 요청 두 건의 총 처리 시간이 3.659초에서 **2.917초**로 줄었습니다. 긴 답변과 도구 호출을 함께 보냈을 때는 도구 결과가 **0.617초** 만에 먼저 도착했습니다.

| 요청 2건 | 순차 처리 | 동시 처리 | 처리량 증가 |
|---|---:|---:|---:|
| 샘플링 2건 | 3.659초 | 2.917초 | **25.5%** |
| 도구 호출 2건 | 0.831초 | 0.789초 | **5.2%** |
| 샘플링과 도구 호출 | 2.881초 | 2.751초 | **4.7%** |

QALT 2.2와 KO DFlash 2를 사용해 예열 후 3회 측정한 중앙값입니다. 동시 처리한 56건 모두 순차 처리 결과와 일치했습니다. 개별 요청의 대기 시간은 늘어날 수 있습니다. 같은 시드를 입력해도 2.1과는 답변이 달라질 수 있습니다. [적용 조건과 재현 방법](docs/paired-sampling.md) · [측정값](docs/glimmer-2.2.jsonl)

## QALT 2.1과 Basalt 0.11.0 비교

RTX 5090 Laptop 한 장에서 캐시 없이 4,015~31,007토큰의 운송 기록을 읽었을 때 Basalt 0.11.0보다 **첫 토큰 대기 시간이 6.3~11.7% 짧았습니다.** 두 엔진 모두 운송장 번호를 9회 전부 맞혔습니다.

| 동시 요청 2건 | Basalt 0.11.0 | QALT 2.1 | 처리량 증가 |
|---|---:|---:|---:|
| 짧은 입력 | 138.5 tok/s | **173.6 tok/s** | +25.3% |
| 긴 입력 | 111.7 tok/s | **132.7 tok/s** | +18.7% |

두 요청이 각각 256토큰을 생성할 때까지 입력 처리를 포함한 합산 속도입니다. 같은 입력 토큰, NVFP4 모델, 기본 DFlash 2, 262,144토큰 설정에서 워밍업 후 3회 중앙값을 비교했습니다. 이전 버전 비교에서는 그리디 텍스트 대화를 사용했습니다. [측정 방법과 제한](docs/Glimmer-2.1.md) · [실측 원본](docs/glimmer-2.1.jsonl)

## Windows · RTX 5090 Laptop 24GB

1. Windows용 64비트 Python 3.13과 py 런처, CUDA 13 호환 드라이버를 준비하세요. 여유 디스크 25GB가 필요합니다.
2. [2.9.0 ZIP 파일](https://github.com/kea9997/QALT/releases/download/v2.9.0/QALT-v2.9.0.zip)을 쓰기 가능한 폴더에 풀고 **`qalt-install.cmd`**를 더블클릭하세요. 첫 실행 시 GPU 0을 확인하고 전용 가상환경에 필요한 패키지를 설치합니다.
3. [기본 모델](https://huggingface.co/Bzzimmy/Muse-Glimmer-1.5-30B-NVFP4-Uncensored)과 [드래프터](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)의 이용 조건을 확인한 후 다운로드를 승인하세요. 기본 모델은 커뮤니티의 무검열 변형이며 파일 크기는 합계 약 19.3GB입니다.
4. [대시보드](http://127.0.0.1:8089/)에서 대화를 시작하세요. 첫 요청에 가중치를 불러옵니다. 실행 중에는 터미널을 열어 두세요.

`qalt-start.cmd --check`는 설치 없이 GPU와 모델 파일 유무만 검사합니다. `--download`는 기본 모델 다운로드를 재개하거나 기존 파일의 해시를 확인합니다.

## Linux · RTX 3090 한 장 또는 두 장

[CUDA와 PyTorch 준비](glimmer/README.md#build-and-run) 후 모델과 드래프터 경로를 실제 디렉터리로 바꾸고 프로젝트 루트에서 실행하세요.

```bash
export MODEL=/path/to/INT4
export ASSISTANT=/path/to/INT4-assistant
export QALT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash glimmer/build.sh
python -m glimmer.launch
```

여유 VRAM이 21GiB 이상인 3090에 모델을 하나씩 실행합니다. 한 장만 쓰려면 `--device 0`, 브라우저가 없는 서버에서는 `--no-browser`를 붙이세요. 공용 API는 `http://127.0.0.1:18090/v1`입니다. 각 대시보드의 채팅은 해당 GPU에서 실행됩니다.

## 속도 측정

[벤치마크 실행](http://127.0.0.1:8089/benchmark)으로 첫 본문 대기시간, 전체 처리량, 요청별 디코드 속도와 자연 종료 횟수를 확인하세요.

| 3090 두 장 · 짧은 요청 4개 | 총 소요 시간 중앙값 | 경과 시간 기준 처리량 중앙값 |
|---|---:|---:|
| 한 번에 하나 | 3.824초 | 154.81 tok/s |
| 한 번에 두 개 | 1.936초 | 300.58 tok/s |

각 설정을 세 번씩 측정했습니다. 모델이 올라온 상태에서 준비 요청을 제외하고 측정한 값입니다. 출력 길이는 달랐습니다. 동시 처리량이 약 **1.94배**로 늘었으며 요청 하나는 GPU 한 장에서 실행됩니다. [실측 CSV](docs/global-pool.csv) · [재현 방법](docs/GLOBAL.md)

[기존 모델과 고급 설정](REFERENCE_KO.md) · [Mistral Nano 95B](nano/README.md) · [DeepSeek](docs/LINUX_MULTIGPU.md) · [버그 제보](https://github.com/kea9997/QALT/issues/new?template=bug_report.md)

소스에는 MIT 라이선스가 적용됩니다. [외부 코드](src/LICENSE-ggml.txt)와 모델의 이용 조건은 각각 확인하세요. 배포본에는 가중치와 인증 정보가 없습니다.
