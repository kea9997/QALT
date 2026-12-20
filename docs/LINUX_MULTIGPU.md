# QALT on Linux with two RTX 3090s

[English](../README.md) · [한국어](../README_KO.md) · [Engine options](../linux3090/README.md)

Choose the model first. Each backend has its own build, model files and launch command. Both run on two 24 GB RTX 3090s and leave the Windows installation unchanged.

| Model | What you can do | Setup |
|---|---|---|
| **Mistral Nano 95B** | Use 128K or 256K context with MTP, reuse prompt prefixes and lend VRAM between requests. | [Build the Nano server](../nano/README.md#build-and-run) |
| **DeepSeek V4.1 Flash 1214** | Run the seven-shard model from the command line and choose how to divide the work between GPUs. | [Install DeepSeek](#install-or-update) |

The rest of this guide covers **DeepSeek 1214**. Wave 3 `turbo` is the default. Choose `speed` to distribute experts or `split` to assign 20 layers to each card. These engines build outside the checkout.

## Install or update

Use Linux x86-64, a Zen 3 compatible CPU (the build uses `-march=znver3`), Bash, GNU patch, g++ with C++17, CUDA 13.2 with cuBLAS, a compatible NVIDIA driver and Python 3.11+. The tested host had 128 GB RAM. The launcher expects exactly two RTX 3090s, with the display on card 0. Inference requires at least 108 GiB available RAM and 22,400 / 23,000 MiB free VRAM on cards 0 / 1. The check skips these capacity thresholds.

For a new installation, clone the full repository. For an upgrade, run `git pull --ff-only` in your existing checkout and reuse your Python environment.

```bash
git clone https://github.com/kea9997/QALT.git
cd QALT
python3 -m venv .venv
source .venv/bin/activate
```

From the repository root, adjust the toolkit and deployment paths for your system.

```bash
export CUDA_HOME=/usr/local/cuda-13.2
export DEPLOY="$HOME/qalt-3090"
python3 -m pip install -r requirements.txt
python3 linux3090/check_isolation.py
python3 src/install_1214.py
python3 src/install_1214.py --verify
```

The [1214 release](https://github.com/kea9997/QALT/releases/tag/assets-1214-v1.0.0) supplies three EAGLE files under `eagle/` and `models/hot_experts_general.bin`. Installation requires hard links, verifies SHA-256 and preserves conflicting files. Use `--archive PATH` for an offline ZIP.

**First installation** — [Prepare the seven GGUF shards and Linux model files](../linux3090/README.md#prepare-the-model) before the check. The installer supplies acceleration assets only. Allow about 223 GB for the original shards and another 6.32 GB for the base pack, plus space for assets and compilation.

**Upgrade** — Reuse a matching 1214 deployment. To keep the old engine available for rollback, select a new directory and link the existing assets before building. The staging script refuses to overwrite an engine.

```bash
OLD="$DEPLOY"
DEPLOY="$(mktemp -d "$HOME/qalt-3090.XXXXXXXX")"
for name in model qalt-data files.json G16-SHA256SUMS; do
    if [ -e "$OLD/$name" ]; then ln -s "$OLD/$name" "$DEPLOY/$name"; fi
done
```

Keep the original asset directory while these links are in use. If the asset version changes, prepare fresh data instead.

## Build, check and run

```bash
python3 linux3090/stage.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" --check
```

Staging verifies 71 source hashes, applies the overlays to a temporary copy and builds `turbo/bin/libqalt_turbo.so` for `sm_86`. The check validates the GPU models, seven shard sizes, base size, LIN1 rank, tokenizer and library ABI without opening the model. It checks EAGLE when present and verifies the optional `G16-SHA256SUMS` manifest. It does not hash the full GGUF files.

Once both GPUs have capacity, start the interactive prompt. Enter `/exit` to quit.

```bash
python3 linux3090/run.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" turbo --mode exact "What is 17 times 23?"
```

See [other engines and tuning](../linux3090/README.md#engine-options). To audit an installed Windows copy, [save and compare hashes with `verify_single.py`](../linux3090/README.md#windows-verification).

## Measured decode speed

Linux, Ryzen 9 5950X, 128 GB RAM, two RTX 3090 24 GB cards at PCIe 4.0 ×8 each, no peer access. The model was AtomicChat 1214 IQ2_XXS with Q3_K Engram. Fast used full prefill, a 0.60 threshold and fixed EAGLE depth 1. Rates exclude the first token and divide total decode steps by total decode time.

| Session | Fast, eight prompts | Exact, one dual-route run |
|---|---:|---:|
| Wave 2 clean-system peak, zero swap, fully pinned | **48.35 tok/s** | **37.02 tok/s** |
| Wave 3 defaults, separate fully pinned session | 36.28 tok/s | 27.45 tok/s |

The sessions had different host conditions. There is no matched clean-boot comparison between waves. The Wave 2 peak is a historical measurement, not a prediction for Wave 3.

Wave 3 defaults came from a separate 73-request ablation including nine warmups. Tests restored the expert cache and ran in both orders. The comparisons below matched output and workload. Negative values mean less time per verification window. The effects cannot be added to predict throughput.

| Enabled in dual mode | Fast change | Exact change |
|---|---:|---:|
| `route_graph` | −0.022 ms | −0.648 ms |
| `packed_draft` | −0.476 ms | Speculation disabled |
| `split_head` | −0.091 ms | +0.615 ms |

Splitting the output projection also freed about 217 MiB on the primary GPU. For exact workloads, benchmark `QALT_SPLIT_HEAD=0` before launch. The other tested options remain off by default.

**Leave pinning automatic initially.** The default caps pinned expert memory at 88,064 MiB (86 GiB) and budgets 24 GiB of headroom. Check available RAM and swap with `free -h`. Only consider `--pin-mib 98304` (96 GiB) on a freshly booted, idle host with enough memory. This overrides the protective cap and can trigger the OOM killer. Full pinning alone does not guarantee the peak.

## Optional CUDA device probe

Use an available Linux x86-64 development host with Bash, CMake 3.24+, a C++17 host compiler supported by NVCC, Make or Ninja, and CUDA 13 with cuBLAS. Put `nvcc` on PATH or set `CUDACXX` before the first configure. A compatible NVIDIA driver and an available GPU are needed to run the executable. Building does not start inference or contact any other host.

From the repository root, choose one build. The default targets both RTX 3090 cards because each is `sm_86`. The universal option also builds for RTX 40 and RTX 50.

```bash
bash build_linux.sh               # 86-real
bash build_linux.sh --universal   # 86-real, 89-real, 120-real, 120-virtual
```

The script runs CMake against `src/` in `build/linux/`. On non-Windows hosts the [CMake project](../src/CMakeLists.txt) builds only [qalt_cuda_probe](../tests/linux_cuda_probe.cu). It links cuBLAS and compiles the production [FP4/FP8 helpers](../src/low_precision.cuh) without the Windows worker, MSVC options, `delayimp` or DLL delay loading. Windows still uses `.\build.cmd --universal`.

### Check both devices

Inspect the local device list and topology before selecting IDs. The commands below assume local GPUs 0 and 1 are available. With a multi-configuration CMake generator, look for the binary under `build/linux/Release/`.

```bash
nvidia-smi -L
nvidia-smi topo -m
CUDA_VISIBLE_DEVICES=0 ./build/linux/qalt_cuda_probe
CUDA_VISIBLE_DEVICES=1 ./build/linux/qalt_cuda_probe
CUDA_VISIBLE_DEVICES=0,1 ./build/linux/qalt_cuda_probe
```

- A single visible GPU is numbered 0 inside the process. Confirm each individual run reports the intended GPU, `sm_86`, cuBLAS initialization and a passing FP4/FP8 round trip.
- The combined run should list two GPUs and report peer-access capability for **both directions**. Missing devices, CUDA errors or failed conversions return a nonzero exit code. Confirm the device count separately. The probe accepts one device.
- Peer access can be unavailable even when both cards pass. The check does not enable peer access or measure transfer speed. Do not assume that two cards provide one contiguous allocation.
- If compilation fails, check `nvcc --version`, `cmake --version` and the selected host compiler. If the probe cannot launch a kernel, check the compiled architectures and the driver. Keep a separate build directory for a different toolkit or compiler.

## Mistral Nano on two RTX 3090s

The separate [`nano/` native CUDA backend](../nano/README.md) runs NemoChonk-Nano-95B with MTP and 128K context by default. [Enable 256K](../nano/README.md#optional-256k-window-on-two-rtx-3090s) with `QALT_NANO_CONTEXT=262144 bash nano/start.sh`. It builds directly from the checkout and uses its own server and benchmarks.
