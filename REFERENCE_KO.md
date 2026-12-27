<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>

# QALT

[![QALT · Glimmer 30B on RTX 5090 Laptop or RTX 3090 · Nano 95B on dual RTX 3090](docs/assets/banner.svg)](https://kea9997.github.io/QALT/?lang=ko)

[![Glimmer](https://github.com/kea9997/QALT/actions/workflows/glimmer.yml/badge.svg?branch=main)](https://github.com/kea9997/QALT/actions/workflows/glimmer.yml) [![Nano API](https://github.com/kea9997/QALT/actions/workflows/nano.yml/badge.svg?branch=main)](https://github.com/kea9997/QALT/actions/workflows/nano.yml) [![License MIT](https://img.shields.io/badge/License-MIT-c01962?labelColor=21142f)](LICENSE) [![QALT v1.12.0](https://img.shields.io/badge/release-v1.12.0-006979?labelColor=21142f)](https://github.com/kea9997/QALT/releases/tag/v1.12.0)

**QALT v1.12.0**에서 RTX 3090 한 장(리눅스, SM86 INT4)이 RTX 5090 Laptop(Windows, SM120 NVFP4)과 **Glimmer 실측 속도와 기능 모두에서 동등한 수준**에 도달했습니다. **SM86 INT8 Tensor Core 프리필**로 4K 입력은 **2,899.8 tok/s(+62.4%)**, 16K 입력은 **2,779.6 tok/s(+60.2%)**를 기록했습니다.

[공식 홈페이지](https://kea9997.github.io/QALT/?lang=ko) · [3090과 5090 Laptop 비교](#rtx-3090과-rtx-5090-laptop-비교) · [Truth 200 1위 (#68)](https://github.com/yunjingyu/TruthBenchmark-Results/issues/68) · [Nano 256K 실측](docs/NANO_256K.md) · [하드웨어 선택](#하드웨어-선택) · [벤치마크](#벤치마크) · [에이전트 연결](#에이전트와-도구-연결) · [v1.12.0 릴리스 노트](https://github.com/kea9997/QALT/releases/tag/v1.12.0)

## 하드웨어 지원 표

| GPU | 실행 환경 | 모델 | 문맥 | 설치 |
|---|---|---|---|---|
| RTX 5090 Laptop · 24GB | Windows · SM120 | Muse Glimmer 1.5 30B NVFP4 + DFlash-2 | 262K | [Windows 빠른 설치](#2줄로-끝나는-windows-빠른-설치) |
| RTX 3090 한 장 · 24GB | Linux · SM86 | Muse Glimmer 1.5 30B INT4 QAT + DFlash-2 | 262K | [리눅스 빠른 시작](#리눅스-rtx-3090-한-장으로-빠른-시작) |
| RTX 3090 두 장 · 48GB (2 × 24GB) | Linux · SM86 | Mistral Nano 95B IQ3_XXS + MTP · GPU 샘플링 | 256K | [Nano 설치](#미스트랄-나노-95b--rtx-3090-두-장에서-256k) |

## Glimmer

### RTX 5090 Laptop 한 장에서 Muse Glimmer 1.5 30B 실행

Windows에서 **Glimmer NVFP4는 [Truth Benchmark 200](https://yunjingyu.github.io/TruthBenchmark-Results/) 30B 부문 1위**를 기록했습니다. 웜 슬립은 `HostPrefix` KV 캐시를 유지하며 약 **1.3초** 만에 복귀합니다. `--idle 0`으로 설정하면 전원 연결 중에는 모델을 유지하고, 게임이나 다른 CUDA 작업을 시작하거나 배터리로 전환하면 스마트 자동 언로드가 VRAM을 비웁니다.

**드래프터 자동 조절**의 기본값은 `auto`입니다. 제안 토큰이 계속 채택되면 DFlash-2를 유지하고 연속으로 거절되면 한 토큰씩 생성하는 비용을 직접 측정합니다. [모드 선택과 저수락률 시험](docs/G16.md#adaptive-drafting)

**[Windows 소스 패키지 받기 (v1.12.0)](https://github.com/kea9997/QALT/releases/download/v1.12.0/QALT-Glimmer-v1.12.0-Windows.zip)** · [공식 리더보드](https://yunjingyu.github.io/TruthBenchmark-Results/) · [Truth 200 #68 기록](https://github.com/yunjingyu/TruthBenchmark-Results/issues/68) · [원본 Gist](https://gist.github.com/kea9997/54f61a9f715088707cef333b1d41fa2d) · [내 GPU 실측 공유하기](https://github.com/kea9997/QALT/issues/new?template=benchmark.md)

| Truth Benchmark 200 (#68) · 단일 RTX 5090 Laptop 24GB | 결과 | 핵심 강점 |
|---|---:|---|
| **종합 점수** | **184 / 200 (92.00%)** | **30B 단독 1위** · `limits=0`, `loops=0` |
| **영역별 점수** | 수학 **50/50** · IFEval **49/50** | 과학 **45/50 (90%)** · 코딩 **40/50 (80%)** |
| **디코드 속도** | 평균 **185.74 tok/s** | 가중 평균 **169.63 tok/s** · 최고 **296.87 tok/s** · `1.58M` 토큰 (단문 채팅 `~266 tok/s`) |
| **프리필 속도** | **2,400–2,850+ tok/s** | Dense 글로벌 어텐션 기본값 · 262K 문맥 · `131K` 최대 출력 |
| **온디맨드 로컬 비전** | 상주 VRAM **0 MiB** | 50레이어 SM120 ViT · 텍스트 디코드 손실 **0%** · OpenAI `image_url` 호환 |

RTX 5090 Laptop(24GB, SM120, AC 전원)에서 `bf16-first`, Dense 글로벌 어텐션, `T=0.5`, `top_p=0.95`, 적응형 DFlash-2(`cal=120`), `max_tokens=98,304`, `AnswerBudget` 4,096 예약 설정으로 실측했습니다. 이전 65K 한도에서 잘렸던 코딩 문항(`Q84` 95,834토큰, `Q85` 69,931토큰)도 모두 자연 통과했습니다. 세부 설정과 재현 안내는 [docs/G16.md](docs/G16.md#glimmer-v190-highlights--truth-benchmark-200-68)에서 확인할 수 있습니다.

### 2줄로 끝나는 Windows 빠른 설치

ZIP을 풀고 해당 폴더에서 아래 두 명령만 실행하세요. Windows용 64비트 Python 3.13과 `py` 실행기, CUDA 13 호환 드라이버, 디스크 여유 공간 약 25GB가 필요합니다. 설치 도구가 GPU와 의존성(비전용 `pillow==13.0.0` 포함)을 확인한 뒤 [모델 두 개](docs/G16.md#windows-single-gpu-nvfp4) 약 19.3GB 다운로드 여부를 묻습니다. 다음부터는 마지막 명령만 실행하면 됩니다.

```powershell
.\qalt-glimmer-setup.cmd
.\qalt-glimmer.cmd
```

**Hermes, Cline, Cursor, Open WebUI, DeepSeek Harness**에 연결하려면 한 줄로 OpenAI 호환 API와 한영 대시보드를 함께 띄우세요 (`--idle 0`을 주면 전원 연결 시 상시 로딩 + 웜 슬립·스마트 자동 언로드가 동작합니다).

```powershell
$env:QALT_API_KEY = & .\.venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(32))"
.\.venv\Scripts\python.exe -X utf8 -m glimmer.local_api --port 18090 --idle 0 --dashboard-port 8089
```

엔드포인트: `http://127.0.0.1:18090/v1` · 모델 ID: `muse-glimmer-1.5-30b-nvfp4` · 대시보드: `http://127.0.0.1:8089/` (텍스트, SSE 스트리밍, 도구 호출, OpenAI `image_url` 이미지 입력 지원).

#### 선택: 한국어 특화 DFlash-2 드래프터 (`KO-DFlash2`, 한글 산문 `+20.9%` · 완전 무손실)

[`bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch`](https://huggingface.co/bjh1004/Muse-Glimmer-1.5-KO-DFlash2-Basalt-Patch)(Apache-2.0)의 5블록 드래프터 패치를 한 줄로 SHA256 검증·변환해 별도 폴더에 설치합니다(기본 assistant 원본은 유지).

```powershell
.\.venv\Scripts\python.exe -m glimmer.apply_ko_dflash2
.\qalt-glimmer.cmd --assistant ko --chat
# 또는 로컬 API (전원 상시 로딩 + 웜 슬립 + 스마트 자동 언로드 + KO-DFlash2):
.\.venv\Scripts\python.exe -X utf8 -m glimmer.local_api --port 18090 --idle 0 --assistant ko --dashboard-port 8089
```

환경변수 `QALT_ASSISTANT=ko`로 기본값 고정 가능(원복은 `--assistant stock` 또는 해제). RTX 5090 Laptop `ABBA` 교차 실측(그리디 `T=0`, **토큰 100% 완전 일치**): 한글 산문 **`+20.89%`**(`78.59 → 95.00 tok/s`, 소설 **`+36.09%`**), 한글 실용 **`+9.50%`**, 영어 코딩 **`+1.50%`**, 영어 추론 `-0.46%`. 상세 안내: [docs/G16.md](docs/G16.md#optional-korean-drafter-ko-dflash2)

짧은 첫 질문은 `.\qalt-glimmer.cmd --chat --effort low --limit 256`으로 시험하세요. 기본 실행은 `xhigh`이며 최대 8,192토큰입니다. 업그레이드할 때는 먼저 공유 서버를 종료하고 새 폴더에서 압축을 푼 뒤 기존 `models`를 재사용할 수 있습니다.

<details>
<summary>이전 v1.8.0 100문항 간결 모드 회귀 검사 결과</summary>

| RTX 5090 Laptop 24GB · 100문항 | 종합 디코드 | 총 시간 | 자연 종료 | 정답 검사 |
|---|---:|---:|---:|---:|
| 기존 간결 모드 | 165.56 tok/s | 119.83초 | 95/100 | 19/19 |
| v1.8.0 간결 모드 | **169.09 tok/s** | **116.06초** | **100/100** | **19/19** |

12월 23일 같은 디코더로 두 설정을 교차 측정했습니다. 사용자 질문과 192·256토큰 한도는 같고, 9건의 시스템 지시가 바뀌었습니다. 나머지 91건의 출력 토큰은 모두 일치했습니다. 생성량은 12,203개에서 11,817개로 줄었습니다. 2.1% 향상에는 답변 구성의 영향이 포함됩니다. 자연 종료는 정답을 보장하지 않습니다.

</details>

[프롬프트 100개 비교](https://kea9997.github.io/QALT/?lang=ko&suite=v180#results) · [누적 결과 CSV](docs/glimmer-v180.csv) · [측정 조건과 재현 방법](docs/G16.md#glimmer-v180-results) · [기존 v1.7.0 결과](docs/G16.md#glimmer-v170-results) · [이전 Basalt 비교](docs/G16.md#streaming-nvfp4-mlp-weights)

### 리눅스 RTX 3090 한 장으로 빠른 시작

RTX 3090 한 장에서 Glimmer INT4 QAT와 기본 INT4 DFlash-2를 **262K** 문맥으로 실행할 때 VRAM 사용량은 **20.9–21.6 GiB**였습니다. Meta 기본 INT4와 `electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored`를 모두 지원합니다.

[리눅스 설치 조건](glimmer/README.md#build-and-run)을 확인하고 `MODEL`과 `ASSISTANT`에 각 가중치 디렉터리 경로를 지정한 뒤 저장소 루트에서 실행하세요.

```bash
export QALT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
bash glimmer/build.sh
python -m glimmer.local_api --backend int4 --device 0 --ctx 262144 --port 18090 --dashboard-port 8089 --idle 0 --smart-unload \
  --model "$MODEL" --assistant "$ASSISTANT"
```

생성한 키와 모델 ID `muse-glimmer-1.5-30b-int4`로 `http://127.0.0.1:18090/v1`에 연결하세요. 대시보드는 `http://127.0.0.1:8089/`에서 열 수 있습니다.

FP16 GPU 샘플링과 CUDA 그래프 재실행을 사용한 실측 결과입니다. `T=0.5`, `top_p=0.95`, `top_k=64`에서 수학 추론(`effort=high`)은 **247–252 tok/s**, 파이썬 코딩은 **211.8 tok/s**(DFlash-2를 끈 42.0 tok/s 대비 5.04배), 한국어 SSE 스트리밍은 **144–150 tok/s**였습니다. 시드를 고정한 모든 시험에서 동일한 토큰을 재현했습니다. [서버 옵션과 실측 조건](glimmer/README.md#single-gpu-api)

#### RTX 3090 한 장에서 쓰는 Glimmer의 모든 기능

두 GPU 모두 262K 문맥, GPU 샘플링, 반복 생성 방지 기능과 대시보드를 지원합니다. GPU가 두 장이면 `--device 1`로 RTX 3090 한 장만 사용하고 GPU 0은 다른 작업에 온전히 남겨 둘 수 있습니다.

- **온디맨드 로컬 비전**은 이미지가 들어올 때만 50레이어 BF16 ViT(`glimmer/vision_sm86.py`)가 `model-00004-of-00004.safetensors`에서 텐서 1,309개를 순차적으로 읽습니다. OpenAI `image_url`에 base64 데이터 URL을 넣어 보내세요. 이미지 인코딩부터 답변 완료까지 **1.06초**(생성 305.3 tok/s)가 걸렸고 비전용 상주 VRAM은 **0.0 MiB**였습니다.
- **웜 슬립(Warm Sleep)과 `HostPrefix` 캐시 유지**를 지원합니다(`glimmer/sm86_warm.py`). 절전 중 VRAM 사용량이 **20,784 MiB에서 764 MiB**로 줄었습니다. 호스트 RAM에서 복귀하는 데 **1.44초**, 4 GiB LRU 캐시에서 **2,006토큰 중 1,990토큰**의 KV를 복원하는 데 **19.5 ms**가 걸렸습니다.
- **`KO-DFlash2`**로 한국어 산문 생성 속도가 **8.8%** 빨라졌습니다(125.19 → 136.22 tok/s). 기본 드래프터와 비교한 결과 출력 토큰이 **100% 일치**했습니다(768/768).

기존 서버를 종료하고 `MODEL`과 `QALT_API_KEY` 설정은 유지하세요. 첫 명령은 텐서 83개로 구성된 Apache-2.0 패치를 SM86용 fractional INT4로 변환합니다. 두 번째 명령으로 한국어 드래프터를 적용한 API 서버를 시작하세요.

```bash
python -m glimmer.apply_ko_dflash2 --format int4
python -m glimmer.local_api --backend int4 --device 0 --ctx 262144 --model "$MODEL" \
  --assistant ko --port 18090 --dashboard-port 8089 --warm-sleep --host-prefix-mib 4096
```

변환기는 `~/.local/share/muse-glimmer-15/models/INT4-assistant`를 먼저 찾고, 없으면 `models/INT4-assistant`를 사용합니다. 별도 경로를 쓰려면 변환 명령에 `--stock-dir "$ASSISTANT" --out-dir "$PWD/ko-int4"`를 추가하고 실행 명령의 `--assistant ko`를 `--assistant "$PWD/ko-int4"`로 바꾸세요.

#### RTX 3090과 RTX 5090 Laptop 비교

RTX 3090 24GB 한 장에서 Muse Glimmer 1.5 30B INT4 QAT와 `KO-DFlash2`(`--assistant ko`)를 사용했습니다. **SM86 INT8 Tensor Core 프리필**을 적용한 전후의 처리량은 다음과 같습니다.

| 입력 길이 | 적용 전 (tok/s) | INT8 적용 후 (tok/s) | 향상률 |
|---|---:|---:|---:|
| 4K | 1,785.5 | **2,899.8** | **+62.4%** |
| 16K | 1,735.6 | **2,779.6** | **+60.2%** |

4K에서는 RTX 5090 Laptop의 프리필 실측 범위(2,400–2,850+ tok/s) 상단에 도달했고 16K에서도 동등한 속도를 냈습니다. 기본값은 `QALT_SM86_INT8_PREFILL=all`입니다. G16의 `bf16-first`와 같은 방식으로 첫 네 레이어(`0..3`)의 어텐션은 FP16 연산을 그대로 유지합니다. 서버를 시작하기 전에 `QALT_SM86_INT8_PREFILL=mlp`로 설정하면 MLP에만 INT8을 적용하고, `QALT_SM86_INT8_PREFILL=0`으로 설정하면 INT8 프리필을 끕니다.

두 GPU에 같은 프롬프트를 입력했습니다. **생성 속도**는 전체 생성 토큰 수를 전체 생성 시간으로 나눈 값입니다(단위 tok/s).

| 측정 항목 | RTX 3090 · SM86 INT4 QAT | RTX 5090 Laptop · SM120 NVFP4 | Laptop 대비 RTX 3090 |
|---|---:|---:|---:|
| `fresh100` · 프롬프트 100개 · `low`, `T=0` | **189.20** | 169.09 | **+11.9%** |
| `fresh100` · 정답 일치 | **19/19** | **19/19** | 양쪽 모두 100% |
| [v1.9.2](docs/G16.md#v192-measurements) · 6개 사례 · `auto` | **198.89** | 204.59 | 97.2% 수준 |
| [v1.9.2](docs/G16.md#v192-measurements) · 6개 사례 · `off` | **49.17** | 41.32 | +19.0% |

RTX 3090에서 `fresh100`은 **100건 중 98건**이 자연 종료됐고 전체 실행 시간은 **199.92초에서 149.88초**로 50.0초 줄었습니다. 최고 온도는 62°C, 최대 팬 속도는 68%, 최대 소비 전력은 299W였습니다. 6개 사례 중 `auto`에서 `tool`은 **393.4 tok/s**, `ko_think`는 **218.8 tok/s**를 기록했습니다.

## 미스트랄 나노 95B · RTX 3090 두 장에서 256K

**[Truth Benchmark 200 #80](https://github.com/yunjingyu/TruthBenchmark-Results/issues/80) · 181/200 (90.5%)**를 IQ3_XXS + MTP로 기록했습니다. **코딩 42/50**, 수학 48/50, 과학 44/50, IFEval 47/50이며 생성 속도는 **가중 평균 132.4 tok/s**(산술 평균 134.6 tok/s)였습니다. `limits=0`, `loops=0`, `flags: []`.

QALT v1.12.0에 포함된 Nano v1.9.0 API는 추가 VRAM 없이 [GPU 샘플링](nano/README.md#gpu-sampling-and-guards)을 지원하고 드래프트 단계에서 먼저 계산한 4,096개 행의 결과를 재사용합니다. 최종 답변용 토큰 확보, 반복 생성과 도구 호출 루프 차단, 중지 문자열 필터를 지원하며 응답에 `timings`와 `effective_settings`를 포함합니다.

별도의 [256K 시험](docs/NANO_256K.md)에서 요청 12개의 평균 생성 속도는 **195.4 tok/s**였습니다. 가장 빨랐던 CSV 생성은 **219.3 tok/s**였습니다.

| 256K 설정 · CUDA 코드 입력 | 프리필 (tok/s) | 생성 (tok/s) |
|---|---:|---:|
| 4,096토큰 | 4,057.2 | 183.2 |
| 16,384토큰 | **4,159.0** | **169.2** |
| 262,016토큰 | 2,620.0 | 125.4 |

표는 별도의 코드 입력 시험입니다. 입력 캐시를 재사용하지 않고 128토큰을 강제 생성했습니다. 입력과 출력의 합은 최대 262,144토큰입니다. [요청별 결과와 원본 데이터](docs/NANO_256K.md) · [입력 길이별 그래프](https://kea9997.github.io/QALT/?lang=ko&suite=256k#results)

### 내 장비에서 시작하기

| 사용 목적 | 실측 환경 | 설치 안내 |
|---|---|---|
| **Mistral Nano 95B**로 128K 또는 256K 문맥에서 긴 코드 다루기 | 리눅스 · RTX 3090 24GB 2장 | [Nano 설치](nano/README.md#build-and-run) |
| **Muse Glimmer 1.5 30B NVFP4**로 로컬 대화하기 · DFlash-2 · 262K | Windows · RTX 5090 Laptop 24GB | [설치와 실행](docs/G16.md#windows-single-gpu-nvfp4) · [바잘트 비교](docs/G16.md#streaming-nvfp4-mlp-weights) |
| **Muse Glimmer 1.5 30B INT4 QAT**로 로컬 API 실행하기 · DFlash-2 · 262K | 리눅스 · RTX 3090 24GB 1장 | [단일 GPU API](glimmer/README.md#single-gpu-api) |
| **DeepSeek V4.1 Flash 또는 Qwen3.8 Flash-Next**로 채팅하고 에이전트 연결하기 | Windows · RTX 5090 Laptop 24GB · RAM 64GB · NVMe 2개 | [Windows 설치](#빠른-시작) |
| **DeepSeek V4.1 Flash 1214**를 두 GPU에서 실행하기 | 리눅스 · RTX 3090 24GB 2장 · RAM 128GB | [DeepSeek 설치](docs/LINUX_MULTIGPU.md#install-or-update) |

**실측과 같은 설정으로 시작하기** · `main`에서 [GGUF 두 개와 MTP 파일을 준비](nano/README.md#reproduce-the-benchmark-model)한 뒤 `QALT_NANO_CONTEXT=262144 bash nano/start.sh`를 실행하세요. 옵션을 생략하면 기본값은 128K입니다. [256K 추가 메모리 요구량](nano/README.md#optional-256k-window-on-two-rtx-3090s)

다른 사양에서도 결과를 비교할 수 있도록 [측정값을 공유해 주세요](https://github.com/kea9997/QALT/issues/new?template=benchmark.md).

<a id="qalt의-작동-방식"></a>

## QALT의 장점

- **긴 코드를 읽고 답을 생성합니다.** 프리필 단계에서 MoE 전문가 연산을 묶어 처리합니다. 생성 단계에서는 MTP가 다음 토큰을 예측하고 본 모델이 후보를 검증합니다. [256K 동작 방식](nano/README.md#optional-256k-window-on-two-rtx-3090s)
- **기존 에이전트를 연결할 수 있습니다.** Windows 서버는 OpenAI·Anthropic 호환 API로 스트리밍과 병렬 도구 호출을 지원합니다. 리눅스 Nano 서버도 [OpenAI 호환 스트리밍과 도구 호출](nano/README.md#streaming-and-tools)을 지원하며 Hermes에서 파일 읽기를 검증했습니다.
- **다른 앱과 GPU 메모리를 나눠 씁니다.** Windows에서는 유휴 상태가 되면 모델을 내리고 다음 API 요청이 들어올 때 다시 올립니다. 리눅스에서는 [Nano의 Python API](nano/README.md#build-and-run)로 요청 사이에 가중치 일부를 RAM으로 옮겼다가 복구할 수 있습니다.
- **SSD 접근을 줄입니다.** 자주 쓰는 전문가 가중치를 VRAM과 RAM에 남겨 두고, 필요한 나머지 가중치는 GPU가 연산하는 동안 읽습니다. [Qwen3.8 실측](#같은-엔진에서-실행한-다른-두-모델)에서는 모든 전문가가 메모리에 들어가 추론 중 SSD에서 읽은 전문가 가중치가 **0바이트**였습니다.

### Nano v1.4.0 실행 예시

기존 v1.4.0에서 로컬 스트리밍 API로 파이썬 코드를 생성한 영상입니다.

![Nano가 Python 함수와 테스트를 생성한 실제 응답 재생](docs/assets/nano.gif)

실제 응답 스트림을 0.25배속으로 재생했습니다. 생성된 코드의 두 가지 검사를 모두 통과했습니다. [영상 다운로드](https://github.com/kea9997/QALT/releases/download/v1.4.0/QALT-Nano-demo.mp4)

<details>
<summary>Windows 엔진의 메모리 관리, 토큰 생성, 도구 호출 원리</summary>

이전 Fast 측정에서는 DeepSeek 전문가의 **44.5%**가 VRAM과 고정 RAM에 들어갔습니다. 한국어 생성 중에는 같은 전문가가 반복해서 선택돼 전문가 요청의 **97.4%**를 VRAM에서 처리했습니다.

```mermaid
flowchart LR
    R[Request] --> A[Dual API / Web UI] --> E[Rust / CUDA engine]
    E <--> S[3-Tap MTP / Prompt Lookup]
    subgraph T[3-Tier Expert Storage]
        V[Hot VRAM cache] <--> P[Pinned RAM] <--> N[Parallel N-NVMe]
    end
    E <--> V
```

- **3단계 메모리.** CUDA·C++17·Rust 코어가 연산 중에도 여러 NVMe에서 데이터를 병렬로 읽고, 자주 쓰는 전문가를 VRAM으로 옮깁니다. 서버와 트레이의 파이썬 의존성은 `numpy`, `regex`, `jinja2` 세 개입니다. 추론에는 PyTorch가 필요 없습니다.
- **추측 디코딩.** 168.5 MB 크기의 3탭 초안 헤드(`eagle_1214.bin`)가 다음 토큰을 예측하고 프롬프트 검색은 입력에서 반복되는 구절을 찾습니다. 두 방식으로 만든 후보를 원본 모델이 검증합니다.
- **저비트 커널.** Q3_K Engram 디코더는 원본 샤드를 직접 읽습니다. IQ2_XXS·IQ3_XXS MoE 커널은 Q8_1과 `__dp4a`를 활용합니다. Tensor Core로 프리필을 가속하고 모델에 따라 FP8·NVFP4·INT8로 KV 캐시를 압축해 64K 컨텍스트를 지원합니다.
- **실행 파일 하나로 세 아키텍처를 지원합니다.** `deepseek41` (DeepSeek-V4.1-Flash-1214 / 1017), `qwen_moe` (Qwen3.8-Flash-Next), `generic_gguf` (Llama, Qwen2, Qwen3, Qwen3.5 Hybrid, Qwen3-MoE, Qwen4-MoE).
- **두 가지 네이티브 API.** OpenAI `/v1/chat/completions`와 Anthropic `/v1/messages`에서 스트리밍과 병렬 도구 호출을 지원합니다. 도구 실행은 클라이언트가 담당합니다.
- **윈도우 트레이와 [한영 대시보드](http://127.0.0.1:8089/).** VRAM·RAM·NVMe 상태를 실시간으로 확인할 수 있습니다. HUD는 애니메이션으로 직전 턴의 MTP 수락률과 전문가 캐시 적중률을 표시합니다. 대기 중 요청이 들어오면 모델이 자동으로 올라옵니다.

</details>

## 벤치마크

### Mistral Nano · 리눅스 RTX 3090 두 장

**256K · IQ3_XXS + MTP · Linux · GPU당 300W** · [빌드 `8eb65f7`](https://github.com/kea9997/QALT/commit/8eb65f7c4b75c6eb7d8657aeeb0ae17ded9b7d4c)

- 요청별 평균 생성 속도는 191.8에서 **195.4 tok/s**로 1.9% 올랐습니다. 완료한 응답 12개 모두 이전 빌드와 출력 토큰이 일치했습니다. 생성 토큰 수와 시간을 각각 합산한 처리량은 **193.0 tok/s**입니다.
- 16K 입력에서 프리필은 0.8% 올랐고 생성은 0.3% 낮아졌습니다. 문맥을 모두 채운 시험에서 프리필은 이전 기록보다 **5.7% 낮았습니다**.
- Hermes에서 출력용 512토큰을 남기고 261,632토큰을 입력해 숨겨진 코드를 찾았습니다. 프리필 3,164.7 tok/s, 생성 129.3 tok/s로 **83.26초**가 걸렸습니다.

[12개 요청과 5개 입력 길이별 결과](docs/NANO_256K.md) · [기존 128K 엔진 비교](docs/NANO_COMPARE.md)

#### 이전 128K 과제별 실측

**NemoChonk-Nano-95B-A7B-Preview-Uncensored-IQ3_XXS** · [`nano/` 네이티브 CUDA 백엔드](nano/README.md) · Wave 4 · `sm_86` · 128K 컨텍스트 + MTP

| 입력 | 프리필 PP (tok/s) | 생성 TG (tok/s) |
|---|---:|---:|
| `short_48` | 712.3 | 124.0 |
| `ctx_512` | 2,121.9 | 139.2 |
| `code_16k` | 3,244.6 | 127.5 |
| `needle_32k` | 3,669.6 | 122.3 |
| `needle_128k` | 3,299.5 | 132.1 |
| `code_128k` | 2,798.7 | 150.1 |

`code_128k`는 CUDA 코드에서 상수를 찾는 과제입니다. 입력 130,944토큰을 읽는 데 46.8초가 걸렸고, 34토큰을 생성했습니다. 표의 생성 속도는 첫 토큰 이후 구간만 측정한 값입니다.

별도 서버 테스트에서 130,944토큰 입력에 숨긴 `L42-703`을 정확히 찾았습니다. 프리필은 3,311.4 tok/s, 생성은 136.5 tok/s였으며 Python 코딩 과제 8개를 모두 통과했습니다.

### Windows 측정 환경과 결과

**ROG Zephyrus G16** · RTX 5090 Laptop 24 GB (`sm_120`) · Intel Core Ultra 9 285H · 64 GB DDR5 · NVMe 2개 · 64K 컨텍스트

디코딩 속도에서는 첫 토큰을 제외했습니다. TTFT는 첫 토큰이 나올 때까지 걸린 시간입니다. 각 행은 개별 실행에서 뽑은 결과로, 입력과 라우팅 설정, 캐시 상태에 따라 달라집니다.

#### DeepSeek-V4.1-Flash-1214

`IQ2_XXS-Engram-Q3_K` · 전체 프리필 · 문맥 65,536토큰

Windows용 QALT [v1.2.0](https://github.com/kea9997/QALT/releases/tag/v1.2.0)의 기본 정밀 모드(Exact)는 전문가 6개를 모두 사용합니다. 동적 모드(Adaptive)는 생성 중 2~6개를 선택합니다. 추론을 켠 14건에서 동적 모드를 사용했을 때 평균 완료 시간이 19.99초에서 **14.14초**로 줄었습니다.

| 과제 | 정밀 (기본) | 동적 (선택) |
|---|---:|---:|
| 추론 켬 · 14건 합산 생성 속도 | 15.39 tok/s | 19.07 tok/s |
| 추론 켬 · 구간 병합 코드 | 14.83 tok/s | 23.22 tok/s |
| 첫 본문까지 평균 | 18.16초 | 12.17초 |
| 완료까지 평균 | 19.99초 | 14.14초 |
| 추론 켬 · 정답과 형식 충족 | 10/10 | 10/10 |
| 추론 끔 · 정답과 형식 충족 | 7/10 | 6/10 |
| 추론 끔 · 512토큰 코드 생성 | 13.00 tok/s | 26.73 tok/s |
| 추론 끔 · 512토큰 4종 합산 | 18.28 tok/s | 35.56 tok/s |

추론을 켠 14건은 모두 정상 종료했습니다. 출력 길이와 캐시 상태가 달랐고 정답형 표본은 10문항입니다. 별도로 동적 모드에서 LRU 캐시와 테스트를 요청하자 8,192토큰을 모두 추론에 쓰고 본문을 반환하지 못했습니다. 긴 코드와 정확도가 중요한 작업에는 정밀 모드를 권장합니다.

512토큰 측정은 생성 속도만 비교합니다. 숫자 나열을 제외하면 동적 모드 합산은 31.01 tok/s입니다. [측정 방법과 재현 명령](docs/BENCHMARKS.md#deepseek-1214-v120)

#### 이전 버전의 별도 측정

아래 결과는 당시 설정에서 측정했습니다. PPL과 출력 일치는 정밀 모드에서 확인했습니다.

| 별도 측정 | 결과 | 조건 |
|---|---:|---|
| 4K / 8K 프리필 | **682.5 / 662.4 tok/s** | 추측 디코딩 끔 |
| 4K / 8K 프리필 | 600.2 / 579.8 tok/s | 검색 + 1214 EAGLE |
| 숫자 | **48.48 tok/s** | 검색만 사용한 별도 캐시 설정 |
| Anthropic 병렬 도구 호출 | **30.45 tok/s** | 프리필 464.2 tok/s · TTFT 0.73s |
| 전문가 상주율 | **44.5%** | (VRAM 1,839개 + RAM 4,997개) / 15,360개 |
| 검증셋 PPL | **3.1491** | `exact` |
| 그리디 출력 일치 | **PASS** | `exact` |

기존 수학 최고 기록과 그 실행을 포함한 합산값은 반복 오답이 확인되어 제외했습니다. [측정 정정](docs/BENCHMARKS.md#historical-correction)

#### 같은 엔진에서 실행한 다른 두 모델

| 항목 | Qwen3.8-Flash-Next | 범용 GGUF · DeepSeek-V4.1-Distill-Qwen-9B |
|---|---:|---:|
| 형식 | IQ3_XXS · 70.91 GB | Q4_K_M · 5.38 GB |
| 1K 프리필 | — | 2,662.6 tok/s |
| 4K 프리필 | **1,943.3 tok/s** | **2,557.2 tok/s** |
| 7.85K 프리필 | 1,904.0 tok/s | — |
| 숫자 | 118.5–122.0 tok/s | — |
| 수학 | 101.4 tok/s | — |
| 코드 생성 | 89.0 tok/s | 80.5–80.6 tok/s |
| 2.5K 연속 생성 | 82.4 tok/s | — |
| 한국어 | 65.8 tok/s | — |
| 캐시 예열 후 PPL | 3.966–4.000 | — |
| 메모리 | 전문가 100% VRAM + RAM 상주 · SSD 전문가 읽기 0 B | VRAM 7,210 MiB · 64K INT8 KV |

모델 크기는 이진 단위(GiB)를 GB로 표기했습니다. Qwen은 `fast`, `vram-only`, 네이티브 MTP와 프롬프트 검색을 사용했습니다. SSD 읽기는 추론 중 전문가를 가져온 양만 집계했습니다. 다른 설정은 [이전 측정 기록](docs/BENCHMARKS.md)을 참고하세요.

## 하드웨어 선택

Windows x64 기준 권장 구성입니다. 벤치마크에 사용한 노트북은 마지막 행에 해당합니다.

| VRAM | RAM | NVMe | 권장 시작점 |
|---:|---:|---|---|
| 16 GB | 32 GB | 1개 | 작은 단일 GGUF로 시작하고 KV 메모리가 부족하면 컨텍스트를 줄이세요. |
| 16 GB | 64 GB | 2개 | GPU 캐시 상한을 낮춰 MoE 오프로딩을 시험하세요. SSD 읽기가 발생할 수 있습니다. |
| 24 GB | 32 GB | 1개 | 9B GGUF로 시작하세요. Qwen MoE는 `ram_mib`를 낮춘 뒤 시도하세요. |
| 24 GB | 64 GB | 2개 | DeepSeek 1214 전문가를 두 드라이브에 분산하거나 Qwen3.8 전문가를 메모리에 상주시킬 수 있습니다. |

## 빠른 시작

아래 명령은 Windows용입니다. 리눅스에서 RTX 3090 두 장을 사용한다면 [Mistral Nano](nano/README.md#build-and-run) 또는 [DeepSeek 1214](docs/LINUX_MULTIGPU.md#install-or-update) 설치 안내로 이동하세요. 모델 파일은 별도로 준비해야 합니다.

### 1. 저장소 복제와 빌드

**Visual Studio용 x64 개발자 PowerShell**에서 실행하세요. Git, MSVC C++17, cuBLAS가 포함된 CUDA 13(`CUDA_PATH`), Rust(`rustc`), Python 3.12를 준비합니다. 실행에는 Python 3.10 이상, 패킹과 초안 헤드 검증에는 3.11 이상이 필요합니다. 윈도우 빌드는 CMake와 Ninja가 있으면 사용하고, 없으면 컴파일러를 직접 호출합니다.

```powershell
git clone https://github.com/kea9997/QALT.git
cd QALT
.\setup.ps1 -Build
```

설치 스크립트는 `.venv`를 만들고 [실행 패키지 세 개](requirements.txt)를 설치합니다. `qalt.json`이 없을 때만 [예제](qalt.example.json)를 복사하고 `sm_86`, `sm_89`, `sm_120`용으로 빌드합니다. 이미 빌드했다면 `-Build`를 빼세요. `-Python`으로 인터프리터를 지정하고 `-SkipVenv`로 해당 환경에 직접 설치할 수 있습니다.

#### DeepSeek 1214 가속 파일 설치

Windows에서 1214를 처음 설치한다면 위 빌드 명령 대신 `.\setup.ps1 -Build -DeepSeek1214`를 실행하세요. 새 설정에서는 1214를 기본 모델로 선택합니다. 기존 `qalt.json`은 그대로 둡니다. GGUF는 아래 B 단계에서 따로 준비하세요.

이미 설치했다면 저장소 루트에서 다음 명령으로 [가속 패키지](https://github.com/kea9997/QALT/releases/tag/assets-1214-v1.0.0)만 받으세요. Python 3.11 이상이 필요합니다. 리눅스에서는 [RTX 3090 두 장 설치 안내](docs/LINUX_MULTIGPU.md)에 따라 모델 준비와 추론을 진행하세요.

```sh
python src/install_1214.py
python src/install_1214.py --verify
```

약 140 MB의 ZIP과 파일 4개의 SHA256을 검사합니다. 첫 설치에는 약 320 MB의 여유 공간이 필요합니다. 오프라인에서는 첫 명령에 `--archive <ZIP 경로>`를 붙이세요. `--verify`는 다운로드 없이 검사만 합니다. 기존 파일이 다르면 중단하므로 사용자 학습본을 보관하려면 별도 복제본에서 설치하세요.

#### v1.2.0으로 업데이트

실행 중인 QALT 서버와 트레이를 종료하고 로컬 변경을 보존한 상태에서 개발자 PowerShell로 실행하세요. 네이티브 DLL이 변경되어 다시 빌드해야 합니다. 기존 `qalt.json`과 모델은 유지됩니다.

```powershell
git pull --ff-only
.\build.cmd --universal
.\qalt.cmd doctor
```

### 2. 환경 점검과 모델 선택

```powershell
.\qalt.cmd doctor
```

설치 전에도 `python src\doctor.py`로 점검할 수 있습니다. 처음 복제한 폴더에는 가중치가 없으므로 파일 누락이 표시됩니다. 아래 **A와 B 중 하나**를 선택하세요. `qalt.json`에서 `models`와 같은 최상위에 `default_model`을 지정합니다. 상대 경로의 기준은 저장소 루트입니다. 쓰지 않는 모델 항목은 지워도 됩니다.

**A · 보유한 GGUF 파일로 60초 안에 설정하기**

`"default_model": "local-gguf"`로 설정합니다. `models` → `local-gguf`의 `shards`에 `["models/my-model.gguf"]`처럼 경로를 하나 넣으세요. 절대 경로도 배열로 지정합니다. `quant`는 파일과 맞춰 주세요. 예제는 `Q4_K_M`과 INT8 KV를 사용합니다. 지원하는 아키텍처라도 토크나이저와 텐서 형식이 맞아야 합니다. 다운로드와 로딩 시간은 모델마다 다릅니다.

**B · NVMe 두 개에 DeepSeek-V4.1-Flash-1214 분산 저장하기**

[AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF)에서 `IQ2_XXS-Engram-Q3_K` 샤드 7개를 받습니다. 아래 `hf` CLI를 쓰거나 직접 내려받으세요. 원본과 패킹 결과를 모두 저장할 공간이 필요합니다. A 경로에는 다른 NVMe의 새 폴더를 입력하세요. B와 코어는 `models/ds1214`에 저장됩니다.

```powershell
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir downloads/ds1214
$a = Read-Host "Stripe A folder on second NVMe"
.\.venv\Scripts\python.exe src/qalt_pack.py pack-deepseek --shards downloads/ds1214/IQ2_XXS-Engram-Q3_K --out-a "$a" --out-b models/ds1214 --ratio 61:39
```

`"default_model": "deepseek-v4.1-flash-1214-iq2-xxs"`로 설정하세요. 패킹 과정에서 원본 Engram 샤드와 두 스트라이프의 경로를 매니페스트에 기록하므로 원본 샤드를 옮기지 마세요. 프롬프트 검색만 쓰려면 `"eagle_path": null`로 지정합니다. 기존 설정은 [예제](qalt.example.json)의 1214 항목과 대조하세요. `eagle_path=eagle/eagle_1214.bin`, `expert_rank=models/hot_experts_general.bin`, `prompt_lookup=true`, `spec_max=7`, `mtp_max=1`, `spec_min_p=0.85`.

### 3. 실행과 대시보드 접속

```powershell
.\qalt.cmd doctor --strict
.\qalt-tray.cmd
Start-Process http://127.0.0.1:8089/
```

**B에서 `models/hot_experts_general.bin`이 없다면 트레이 명령 대신 `.\qalt-server.cmd --no-prewarm-ram`을 실행**하고 브라우저에서 [대시보드](http://127.0.0.1:8089/)를 여세요. 기본 설정으로 터미널에서 실행할 때는 `.\qalt-server.cmd`를 씁니다. 런처는 하나만 실행하세요.

트레이는 대기 상태로 시작합니다. 분홍색 Q를 눌러 메시지를 보내세요. 첫 요청은 모델이 로드될 때까지 기다립니다. 기본 유휴 시간은 20분입니다. API에 인증이 없으므로 로컬 접속만 허용하세요. `cache/kv_snapshots/`의 자동 저장 파일로 입력 내용을 복원할 수 있습니다. 자동 저장을 끄려면 `.\qalt-server.cmd --no-auto-snapshot`을 사용하세요.

DeepSeek 1214에서 **프리셋 → 동적**을 선택하거나 트레이 대신 `.\qalt-adaptive.cmd`를 실행하세요. 전용 실행 파일의 [대시보드](http://127.0.0.1:8096/)와 API(`http://127.0.0.1:8096/v1`)는 8096 포트를 사용합니다. 대시보드에서 모드만 바꾸면 포트는 그대로입니다. 동적 모드는 추론을 강제로 끝내지 않습니다. 요청의 전체 출력 한도와 문맥 한도는 적용됩니다.

## 에이전트와 도구 연결

`GET /v1/models`에 표시된 현재 모델 ID를 사용하세요. 예제는 `local-gguf` 기준입니다. 호스트의 로컬 주소에 접근할 수 있는 Cline, Cursor, Open WebUI에서는 OpenAI 호환 공급자를 선택하고 `http://127.0.0.1:8089/v1`을 입력하세요. 아래 키는 예시입니다.

**curl · OpenAI / Anthropic (Bash)**

```bash
curl http://127.0.0.1:8089/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
curl http://127.0.0.1:8089/v1/messages -H 'Content-Type: application/json' \
  -H 'anthropic-version: 2023-06-01' -H 'x-api-key: local' \
  -d '{"model":"local-gguf","max_tokens":128,"messages":[{"role":"user","content":"Explain KV caching."}]}'
```

**Claude Code · PowerShell**

```powershell
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:8089"
$env:ANTHROPIC_API_KEY = "local"
$env:ANTHROPIC_MODEL = "local-gguf"
$env:CLAUDE_CODE_MAX_CONTEXT_TOKENS = "65536"
claude
```

**Python · OpenAI SDK** (`python -m pip install openai`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8089/v1", api_key="local")
reply = client.chat.completions.create(
    model="local-gguf", max_tokens=128,
    messages=[{"role": "user", "content": "Explain KV caching."}],
)
print(reply.choices[0].message.content)
```

**Hermes Agent** · `config.yaml`의 기존 `providers`에 아래 항목을 추가하고 `custom:local-qalt`를 선택하세요.

```yaml
providers:
  local-qalt:
    base_url: http://127.0.0.1:8089/v1
    api_mode: chat_completions
    api_key: local-only
    default_model: local-gguf
    context_length: 65536
    models:
      local-gguf:
        context_length: 65536
```

## 고급 설정

<details>
<summary>모델 패킹과 저장 장치 설정</summary>

실제 드라이브 문자로 `.\qalt.cmd probe --drives X:,Y:`를 실행해 읽기 속도를 측정합니다. [pack_deepseek](src/pack_deepseek.py)의 `--shards`에는 원본 폴더, `--out-a`와 `--out-b`에는 저장 경로, `--ratio`에는 합이 100인 두 양의 정수 비율을 지정합니다. 중단했다면 같은 인수로 재개하세요. 완료하면 `model.json`이 생깁니다.

Qwen3.8은 GGUF 샤드 두 개를 순서대로 읽습니다. `mtp_dir`에 해당 모델의 초안 가중치 폴더를 지정하세요. 예제의 `balanced`와 `cap16`으로 시작해 `/api/status`에서 메모리 상주 상태를 확인한 다음 `fast`와 `vram-only`를 시험하세요.

</details>

<details>
<summary>MTP 초안 헤드 학습</summary>

별도 환경에서 `python -m pip install -r eagle/requirements.txt`로 [학습 패키지](eagle/requirements.txt)를 설치합니다. [EAGLE 가이드](eagle/README.md)는 1017 실험을 다룹니다. 1214는 `eagle_1214.bin`, `shortlist_1214.i32`, `training_1214.json`을 `eagle/`에 함께 두세요. 체크포인트마다 맞는 헤드가 필요합니다.

</details>

<details>
<summary>라우팅 프리셋</summary>

- 기본값인 `exact`는 선택된 전문가를 모두 유지해 라우팅 손실이 없습니다. 지식 질문과 한국어 등 다국어 답변에 권장합니다. 출력 일치 여부를 확인할 때는 온도를 0으로 설정하세요.
- `adaptive`는 DeepSeek 1214용 동적 선택 모드입니다. 입력 전체를 전문가 6개로 처리합니다. 추론을 켜면 추론 첫 64토큰, 끄면 생성 첫 8토큰을 포함하는 검증 묶음까지 6개를 유지합니다. 이후에는 아래 Turbo의 가중치·메모리 기준으로 2~6개를 선택합니다. 추론 중 반복 신호가 잡히면 검증 묶음이 끝난 시점부터 다시 64토큰 이상 전문가 6개로 처리합니다. 추론이 자연스럽게 끝나면 본문 첫 48토큰을 포함하는 묶음까지 다시 6개를 씁니다. 정확한 답이 필요한 작업에서는 Exact와 결과를 비교하세요.
- `balanced`는 일부 경로를 보수적으로 줄여 데이터 전송량을 낮춥니다.
- `fast`는 캐시에 있는 전문가를 우선합니다. 전환하기 전에 실제 입력으로 품질을 확인하세요.
- `turbo`는 DeepSeek 서버용 실험 프리셋입니다. 자동 프리필에서는 새 입력이 128토큰 이하일 때 균형 모드를 씁니다. 생성은 첫 24토큰을 포함한 검증 묶음까지 균형 모드를 유지합니다. 이후에는 GPU에 있는 후보와 가중치 비중이 26% 이상인 전문가를 유지합니다. RAM에 준비된 후보를 우선하고, 필요하면 가중치가 큰 순서로 추가해 최소 2개, 합계 비중 50% 이상을 확보합니다. 이 근사 방식은 답변을 바꿀 수 있어 정확도가 중요할 때는 정밀 모드를 권합니다.

터보는 최근 구절의 일치율에 따라 초안 길이를 조절합니다. 프롬프트 조회가 켜져 있으면 온도와 관계없이 이미 출력한 숫자 열의 규칙으로 다음 값을 예측할 수 있습니다. 본 모델이 초안을 검증합니다. 반복 억제가 끝나면 다시 가속합니다.

정확도를 우선하는 대화는 `.\qalt-server.cmd --preset exact`로 실행하세요. DeepSeek 1214에서 입력 처리와 생성 모두 라우터가 고른 6개 전문가를 유지합니다. 추론 중에는 반복 감지로 중단하거나 추론 종료 토큰을 넣지 않습니다. 모델의 종료 토큰, 요청의 중지 조건, 전체 출력 한도와 문맥 한도는 적용됩니다.

동적 선택은 `.\qalt-adaptive.cmd`로 실행하세요. 트레이와 별도로 `http://127.0.0.1:8096/v1`을 사용합니다. 동일한 GPU에 모델을 중복으로 적재하지 마세요. Adaptive도 추론 중 반복을 이유로 강제 종료하지 않으며 별도 추론 한도를 받지 않습니다. 요청의 전체 출력 한도와 중지 조건, 문맥 한도는 유지됩니다.

비교할 때는 별도 서버를 `.\qalt-adaptive.cmd --no-auto-snapshot --snapshot-namespace bench36`으로 시작하고 `python tests/deepseek_bench.py --port 8096 --suite adaptive --tokens 512`를 실행합니다. `adaptive-chat`, `adaptive-quality`, `adaptive-code`는 각각 추론을 켠 대화, 정답형 열 문제, LRU 캐시 구현과 테스트 생성을 측정합니다. 각 검사는 KV를 비웁니다. `QALT_IO_STATS=1`일 때 `expert_io.experts_per_layer`는 기각된 초안까지 포함한 검증 묶음의 층당 평균 전문가 수입니다.

DeepSeek 정밀 모드에서 EAGLE 초안의 신뢰도 기준은 설정값과 0.98 중 큰 값입니다. 프롬프트 검색이 켜져 있으면 최근 적중률에 맞춰 반복 구절의 제안 길이를 조절하고 규칙적인 숫자 배열의 다음 값을 제안합니다. 본 모델이 모든 제안을 검증하고 채택한 토큰만 대화에 반영합니다.

Windows 정밀 모드는 검증에 쓰는 모든 전문가가 두 캐시에 각각 들어갈 때 초안용 가중치도 보관합니다. 채택되지 않은 초안은 사용 빈도에 가산하지 않습니다. GPU 캐시를 교체할 때 직전 연산에서 사용한 전문가와 GPU에만 남은 복사본을 우선 보호합니다. SSD에서 새로 읽을 때는 최근 사용 여부에 더 큰 비중을 둡니다. 고정 메모리 전송 중에 첫 SSD 읽기 묶음을 요청합니다.

EAGLE이 연속 8번 신뢰도 기준을 넘지 못하면 다음 세 번의 검증에서 초안 생성을 건너뜁니다. 이후 기준을 넘는 초안이 나오면 원래 빈도로 복귀합니다. 짧은 구절 검색은 한 토큰부터 제안합니다. 두 방식 모두 본 모델의 검증을 거치며 전문가 수와 추론 종료 조건을 바꾸지 않습니다.

전문가 캐시를 채우는 설정에서는 처음 다섯 번의 입력 처리 중 여유 메모리를 확인합니다. 초기 할당에서 빠진 층부터 예산을 배정하며, 설정 상한 안에서 첫 확장은 최대 8GiB, 두 번째는 최대 4GiB입니다. 확장 전 물리 메모리와 커밋 여유가 각각 10GiB 이상 남는지 검사합니다. 새 슬롯은 요청에 따라 채웁니다.

시험 전용 서버를 `.\qalt-server.cmd --preset exact --port 8096 --no-auto-snapshot --snapshot-namespace bench32`로 실행하세요. `python tests/deepseek_bench.py --port 8096 --suite exact --tokens 192`는 온도 0, 추론 끄기 상태에서 네 입력을 정순과 역순으로 측정하고 정답형 열 문제를 검사합니다. `--suite exact-chat`은 추론을 켠 채 코드 추적, 논리, 구간 병합, 후속 질문을 스트리밍합니다. 두 검사 모두 KV 캐시를 지웁니다.

서버를 시작하기 전에 PowerShell에서 `$env:QALT_IO_STATS='1'`을 설정하면 응답의 `expert_io`에 생성 중 전문가 읽기와 전송량이 표시됩니다. 검증에서 탈락한 초안도 포함됩니다. `host_wait_ms`는 GPU 작업과 겹칠 수 있으며 `ssd_mb_tok`에는 입력 처리까지 포함됩니다. `$env:QALT_LEGACY_CACHE='1'`로 시작하면 기존 캐시와 비교할 수 있습니다. 설정을 해제하려면 해당 환경 변수를 제거하세요.

`--suite exact-quality`는 KV 캐시를 비우고 같은 정답형 열 문제를 낮은 추론, 온도 0.6, top-p 0.95, 전체 출력 최대 8192토큰으로 검사합니다. 형식이 다르면 오답으로 채점합니다.

`--suite exact-reuse`는 낮은 추론과 온도 0으로 구간 병합 코드를 생성한 뒤, 동일한 후속 요청을 KV 캐시 재사용 및 초기화 조건에서 각각 실행합니다. 1214 대화 템플릿의 마지막 추론 구분자가 달라질 때 공통 입력을 재사용하는지, 추론과 답변이 일치하는지 확인합니다.

실험용 `.\qalt-turbo.cmd`는 `.\qalt-server.cmd --preset turbo --turbo-thinking-limit 256`와 같은 설정입니다. 도구를 쓰지 않는 OpenAI 호환 터보 채팅의 `reasoning_effort="low"` 요청에만 제한이 적용됩니다. `--turbo-thinking-limit 0`을 추가하면 해제됩니다.

출력 한도가 짧으면 본문에 쓸 토큰을 절반가량 남깁니다. 추론 예산이 64토큰 이상이면 마지막 4분의 1 구간에서 문장이 끝나는 지점을 찾습니다. 추론이 이어질 때는 검증 묶음과 UTF-8 문자가 완성되는 지점에서 추론 종료 토큰을 넣습니다. 본문이 시작되면 첫 48토큰을 포함한 검증 묶음까지 균형 모드를 쓰고 터보로 복귀합니다. RAM 상한을 숫자로 직접 지정한 경우에는 모드를 바꾸지 않습니다. 추론을 일찍 마치면 정확도가 낮아질 수 있습니다. 응답 또는 스트리밍 사용량 이벤트에서 `thinking_limited`로 강제 종료 여부를 확인하세요.

테스트 전용 서버를 `.\qalt-turbo.cmd --port 8096 --no-auto-snapshot --snapshot-namespace bench31`로 시작하고 `python tests/deepseek_bench.py --port 8096 --suite speed`를 실행하세요. 각 검사는 KV 캐시를 비우므로 사용 중인 서버에서는 실행하지 마세요.

- `speed`는 온도 0, 추론 끄기로 네 질문을 정순과 역순으로 측정합니다. `quality`는 Fast와 Turbo의 짧은 답변을 검사합니다.
- `chat`은 온도 0.6, top-p 0.95, 낮은 추론, 최대 8192토큰으로 후속 질문을 포함한 8개 요청을 스트리밍합니다. 본문이 처음 보이기까지 걸린 시간은 `content_s`, 완료까지 걸린 시간은 `wall_s`입니다. 생성 코드는 검토한 뒤 따로 실행하세요.
- `audit`은 추론을 끄고 정답형 10문제와 서술형 1문제로 Exact와 Turbo를 비교합니다. `interactive`는 추가 정답형 6문제를 낮은 추론으로 스트리밍합니다. 서술형 답변의 사실관계는 별도로 검토하세요.

DeepSeek의 `balanced`와 `fast`는 답변을 생성할 때 전문가 6개 중 최소 4개를 유지합니다(`floor=4`). 두 모드에서 채팅 서버는 같은 패턴의 반복을 억제하고, 반복이 계속되면 생성을 멈춥니다. 대시보드의 기본 온도는 0.6입니다.

요청이 없을 때 대시보드에서 변경하거나 `.\qalt-server.cmd --preset exact`로 시작하세요.

터보를 쓰려면 먼저 `.\build.cmd --universal`로 다시 빌드하세요. 대시보드에서 **터보 (실험)** 를 선택하거나 `.\qalt-server.cmd --preset turbo`로 시작합니다. 자동 프리필은 캐시를 제외한 새 입력이 128토큰 이하면 전체 경로를 열고, 129~512토큰이면 VRAM과 RAM을 모두 사용합니다. 513토큰부터는 VRAM만 사용합니다. 이 기준은 실험값입니다. 짧은 질문은 첫 답변까지 조금 더 걸릴 수 있습니다. 프리필 메뉴에서 직접 지정할 수도 있습니다. 실제 선택은 응답의 `timings.effective_prefill`에서 확인하세요. 위 v1.2.0 표는 정밀과 동적 모드만 비교합니다.

두 모드를 비교하려면 `.\qalt-server.cmd --port 8096 --preset fast --tc-prefill --prefill-vram-only --no-auto-snapshot --snapshot-namespace bench28`로 전용 서버를 시작하세요. 로드 후 `python tests/deepseek_bench.py --port 8096 --rounds 2`를 실행합니다. 매번 KV 슬롯을 모두 비우고 두 모드 순서를 바꿉니다. 전문가 캐시는 유지합니다. JSONL 결과에서 엔진 속도와 함께 답변 내용과 길이 제한에 걸린 항목을 확인하세요.

</details>

## 리눅스와 멀티 GPU

**Glimmer INT4**는 [RTX 3090 한 장으로 빠른 시작](#리눅스-rtx-3090-한-장으로-빠른-시작)을 참고하세요. **Mistral Nano 128K / 256K**는 [전용 CUDA 백엔드](nano/README.md)를 사용합니다. 아래 설치 명령은 **DeepSeek 1214**용입니다.

[DeepSeek 설치 및 업데이트 안내](docs/LINUX_MULTIGPU.md)에서 준비물을 확인하세요. 기본 엔진은 Wave 3 `turbo`이며 `speed`와 `split`도 선택할 수 있습니다. CUDA 13.2 경로를 `CUDA_HOME`에 지정하세요. 처음 설치할 때는 가속 파일을 받은 뒤 [GGUF 7개로 외부 폴더를 준비](linux3090/README.md#prepare-the-model)하세요.

```bash
export DEPLOY="$HOME/qalt-3090"
python3 src/install_1214.py
# 최초 설치 시 여기서 모델을 준비하세요.
python3 linux3090/stage.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" --check
python3 linux3090/run.py "$DEPLOY"
```

스왑을 쓰지 않은 Wave 2의 최고 기록은 **48.35 tok/s**였고 `exact`는 **37.02 tok/s**였습니다. 별도 세션에서 Wave 3 기본값으로 36.28 tok/s를 기록했습니다. [옵션별 측정과 `--pin-mib` 주의사항](docs/LINUX_MULTIGPU.md#measured-decode-speed)을 확인하세요. 리눅스 애드온은 해시로 검증한 소스 사본에 패치를 적용합니다. [`verify_single.py`로 설치 전후 파일을 비교](linux3090/README.md#windows-verification)할 수 있습니다.

## 로드맵

리눅스의 단일 GPU 출력 일치 여부를 검증하고 GPU 간 전송 성능과 장애 복구를 시험할 계획입니다.

## 기여 방법

빌드와 검증 방법은 [기여 안내](CONTRIBUTING.md)를 참고하세요. 벤치마크를 공유할 때는 GPU, 양자화 형식, 라우팅 프리셋과 입력 길이를 함께 적어 주세요. 로컬 추론 환경을 구성할 때 다시 찾아볼 수 있도록 [QALT](https://github.com/kea9997/QALT)에 **Star**를 남겨 주세요.

## 라이선스

[MIT](LICENSE) · [ggml 저작권 고지](src/LICENSE-ggml.txt). 모델과 토크나이저에는 각각의 라이선스가 적용됩니다.
