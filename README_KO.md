# QALT · 내 GPU로 실행하는 로컬 AI

[English](README.md) · [日本語](docs/START_JA.md) · [简体中文](docs/START_ZH.md) · [상세 설정과 이전 측정 결과](REFERENCE_KO.md) · [MIT](LICENSE)

**24GB GPU 한 장에서 Muse Glimmer 1.5 30B를 실행합니다.** 2.0.0에 Windows 시작 프로그램, Linux RTX 3090 자동 부하분산, 브라우저 속도 측정을 추가했습니다.

[![QALT 대시보드에서 짧은 요청 4개를 측정한 예](docs/assets/benchmark.png)](docs/assets/demo.mp4)

[**v2.0.0 다운로드**](https://github.com/kea9997/QALT/releases/download/v2.0.0/QALT-v2.0.0.zip) · [30초 시연 영상](docs/assets/demo.mp4) · [GPU 실측 공유](https://github.com/kea9997/QALT/issues/new?template=benchmark.md) · [GitHub에서 스타 주기](https://github.com/kea9997/QALT)

## Windows · RTX 5090 Laptop 24GB

1. Windows용 64비트 Python 3.13과 py 런처, CUDA 13 호환 드라이버를 준비하세요. 여유 디스크 25GB가 필요합니다.
2. [2.0.0 ZIP 파일](https://github.com/kea9997/QALT/releases/download/v2.0.0/QALT-v2.0.0.zip)을 쓰기 가능한 폴더에 풀고 **`qalt-start.cmd`**를 더블클릭하세요. 첫 실행 시 GPU 0을 확인하고 전용 가상환경에 필요한 패키지를 설치합니다.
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
