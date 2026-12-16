<p align="center">
  <img src="docs/qalt_release_card.png" width="100%" alt="QALT · DeepSeek-V4.1-Flash-1214 · RTX 5090 Laptop 24 GB · 682.5 tok/s 4K prefill · 58.05 tok/s math decode">
</p>
<p align="center"><a href="README.md">English</a> | <a href="README_KO.md">한국어</a></p>
<p align="center">
  <a href="https://github.com/kea9997/QALT/blob/main/LICENSE"><img alt="MIT License" src="https://img.shields.io/badge/License-MIT-ff2d87"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="CUDA 13 sm_86 | sm_89 | sm_120" src="https://img.shields.io/badge/CUDA_13-sm__86_%7C_sm__89_%7C_sm__120-38f6d2"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="OpenAI and Anthropic API" src="https://img.shields.io/badge/API-OpenAI_%26_Anthropic-ff2d87"></a>
  <a href="https://github.com/kea9997/QALT/blob/main/requirements.txt"><img alt="3 Runtime Deps" src="https://img.shields.io/badge/Runtime-3_deps-38f6d2"></a>
  <a href="https://github.com/kea9997/QALT"><img alt="Windows x64 + Linux dual RTX 3090" src="https://img.shields.io/badge/Platform-Windows_x64_%2B_Linux_dual_3090-7464c0"></a>
</p>

# QALT

**24 GB 노트북 GPU 한 장으로 223 GB MoE 모델을 실행합니다.** RAM 64 GB와 NVMe 두 개를 갖춘 노트북에서 DeepSeek-V4.1-Flash-1214로 수학 문제를 풀 때 **58.05 tok/s**, 4K 입력을 처리할 때 **682.5 tok/s**를 기록했습니다. 유휴 시간이 지나면 모델을 내려 VRAM 사용량을 **0 MiB**로 줄이고 다음 API 요청을 기다립니다.

[빠른 시작](#빠른-시작) · [벤치마크](#벤치마크) · [하드웨어 선택](#하드웨어-선택) · [에이전트 연결](#에이전트와-도구-연결) · [리눅스 RTX 3090 두 장](docs/LINUX_MULTIGPU.md)

## QALT의 작동 방식

실측 환경에서는 DeepSeek 전문가 전체의 **44.5%**만 VRAM과 고정 RAM에 상주시킬 수 있었습니다. 그런데 한국어 생성 중에는 전문가 요청의 **97.4%**를 VRAM에서 처리했습니다. 라우터가 자주 선택하는 전문가를 GPU에 남겨 둔 덕분입니다.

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

## 벤치마크

**ROG Zephyrus G16** · RTX 5090 Laptop 24 GB (`sm_120`) · Intel Core Ultra 9 285H · 64 GB DDR5 · NVMe 2개 · 64K 컨텍스트

디코딩 속도에서는 첫 토큰을 제외했습니다. TTFT는 첫 토큰이 나올 때까지 걸린 시간입니다. 각 행은 개별 실행에서 뽑은 결과로, 입력과 라우팅 설정, 캐시 상태에 따라 달라집니다.

### DeepSeek-V4.1-Flash-1214

`IQ2_XXS-Engram-Q3_K` · 222.88 GB · `fast` · `vram-only` · 65,536 토큰 · NVMe 61:39

| 512 토큰 생성 | 프롬프트 검색만 (tok/s) | 검색 + 1214 EAGLE (tok/s) |
|---|---:|---:|
| 수학 | 28.80 | **58.05** |
| 숫자 | 24.11 | **30.86** |
| 한국어 | **30.79** | 30.09 |
| 코드 | 20.23 | **21.79** |
| 전체 토큰 수 / 총 디코딩 시간 | 25.30 | **31.07** |

| 별도 측정 | 결과 | 조건 |
|---|---:|---|
| 4K / 8K 프리필 | **682.5 / 662.4 tok/s** | 추측 디코딩 끔 |
| 4K / 8K 프리필 | 600.2 / 579.8 tok/s | 검색 + 1214 EAGLE |
| 숫자 | **48.48 tok/s** | 검색만 사용한 별도 캐시 설정 |
| Anthropic 병렬 도구 호출 | **30.45 tok/s** | 프리필 464.2 tok/s · TTFT 0.73s |
| 전문가 상주율 | **44.5%** | (VRAM 1,839개 + RAM 4,997개) / 15,360개 |
| 검증셋 PPL | **3.1491** | `exact` |
| 그리디 출력 일치 | **PASS** | `exact` |

위 네 작업의 합산 처리량은 **22.8%** 늘었습니다. 두 실행은 가용 캐시가 달랐고, 수학 최고 기록에서 MTP 제안은 0건이었습니다. 이 차이만으로 EAGLE의 단독 효과를 판단할 수 없습니다. 숫자 생성에서는 MTP 제안 166건 중 165건을 채택했습니다.

### 같은 엔진에서 실행한 다른 두 모델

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

위 모델 용량은 이진 단위(GiB)를 GB로 표기했습니다. Qwen은 `fast`, `vram-only`, 네이티브 MTP와 프롬프트 검색을 사용했습니다. SSD 읽기는 추론 중 전문가를 가져온 양만 집계했습니다. 다른 설정은 [이전 측정 기록](docs/BENCHMARKS.md)을 참고하세요.

## 하드웨어 선택

Windows x64 기준 권장 구성입니다. 벤치마크에 사용한 노트북은 마지막 행에 해당합니다.

| VRAM | RAM | NVMe | 권장 시작점 |
|---:|---:|---|---|
| 16 GB | 32 GB | 1개 | 작은 단일 GGUF로 시작하고 KV 메모리가 부족하면 컨텍스트를 줄이세요. |
| 16 GB | 64 GB | 2개 | GPU 캐시 상한을 낮춰 MoE 오프로딩을 시험하세요. SSD 읽기가 발생할 수 있습니다. |
| 24 GB | 32 GB | 1개 | 9B GGUF로 시작하세요. Qwen MoE는 `ram_mib`를 낮춘 뒤 시도하세요. |
| 24 GB | 64 GB | 2개 | DeepSeek 1214 전문가를 두 드라이브에 분산하거나 Qwen3.8 전문가를 메모리에 상주시킬 수 있습니다. |

## 빠른 시작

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
- `balanced`는 일부 경로를 보수적으로 줄여 데이터 전송량을 낮춥니다.
- `fast`는 캐시에 있는 전문가를 우선합니다. 전환하기 전에 실제 입력으로 품질을 확인하세요.

DeepSeek의 `balanced`와 `fast`는 답변을 생성할 때 전문가 6개 중 최소 4개를 유지합니다(`floor=4`). 채팅 서버는 같은 패턴의 반복을 억제하고, 반복이 계속되면 생성을 멈춥니다. 대시보드의 기본 온도는 0.6입니다.

요청이 없을 때 대시보드에서 변경하거나 `.\qalt-server.cmd --preset exact`로 시작하세요.

</details>

## 리눅스와 멀티 GPU

RTX 3090 24 GB 두 장에서는 [리눅스 설치 및 업데이트 안내](docs/LINUX_MULTIGPU.md)를 따르세요. 기본 엔진은 Wave 3 `turbo`이며 `speed`와 `split`도 선택할 수 있습니다. CUDA 13.2 경로를 `CUDA_HOME`에 지정하세요. 처음 설치할 때는 가속 파일을 받은 뒤 [GGUF 7개로 외부 폴더를 준비](linux3090/README.md#prepare-the-model)하세요.

```bash
export DEPLOY="$HOME/qalt-3090"
python3 src/install_1214.py
# 최초 설치 시 여기서 모델을 준비하세요.
python3 linux3090/stage.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" --check
python3 linux3090/run.py "$DEPLOY"
```

스왑을 쓰지 않은 Wave 2의 최고 기록은 **48.35 tok/s**였고 `exact`는 **37.02 tok/s**였습니다. 별도 세션에서 Wave 3 기본값으로 36.28 tok/s를 기록했습니다. [옵션별 측정과 `--pin-mib` 주의사항](docs/LINUX_MULTIGPU.md#measured-decode-speed)을 확인하세요. 윈도우와 RTX 5090 실행 및 빌드 파일은 하나도 변경하지 않았습니다. [`verify_single.py`로 설치 전후 파일을 비교](linux3090/README.md#windows-verification)할 수 있습니다.

## 로드맵

리눅스의 단일 GPU 출력 일치 여부를 검증하고 GPU 간 전송 성능과 장애 복구를 시험할 계획입니다.

## 기여 방법

빌드와 검증 방법은 [기여 안내](CONTRIBUTING.md)를 참고하세요. 벤치마크를 공유할 때는 GPU, 양자화 형식, 라우팅 프리셋과 입력 길이를 함께 적어 주세요. 로컬 추론 환경을 구성할 때 다시 찾아볼 수 있도록 [QALT](https://github.com/kea9997/QALT)에 **Star**를 남겨 주세요.

## 라이선스

[MIT](LICENSE) · [ggml 저작권 고지](src/LICENSE-ggml.txt). 모델과 토크나이저에는 각각의 라이선스가 적용됩니다.
