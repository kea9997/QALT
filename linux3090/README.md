# Linux dual RTX 3090 add-on

[Install or upgrade QALT](../docs/LINUX_MULTIGPU.md#install-or-update) · [Benchmark conditions](../docs/LINUX_MULTIGPU.md#measured-decode-speed) · [Windows verification](#windows-verification)

This experimental Linux prompt CLI targets two RTX 3090 24 GB GPUs and a Zen 3 CPU. Use a full clone of `kea9997/QALT` with the add-on included. No external patch is needed. Use Python 3.11+, the packages in `requirements.txt`, GNU patch, g++ with C++17 and CUDA 13.2 with cuBLAS. Reserve 108 GiB of available host RAM for inference.

## Prepare the model

Run from the checkout root. Set `DEPLOY` to a directory outside the repository. If you already have a matching Linux deployment with `model/`, `files.json` and `qalt-data/`, skip to [build and run](#build-and-run). For upgrades, [link the existing assets into a fresh directory](../docs/LINUX_MULTIGPU.md#install-or-update).

```bash
export DEPLOY="$HOME/qalt-3090"
mkdir -p "$DEPLOY"
python3 src/install_1214.py
python3 src/install_1214.py --verify
```

Place all seven original [AtomicChat IQ2_XXS-Engram-Q3_K shards](https://huggingface.co/AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/b2a70d8f89091a067b597504f0c937904c83813a/IQ2_XXS-Engram-Q3_K) directly in `$DEPLOY/model/`. You can link an existing directory or use the optional Hugging Face CLI below. Keep the shards in place for direct expert reads.

```bash
hf download AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF \
  --revision b2a70d8f89091a067b597504f0c937904c83813a \
  --include "IQ2_XXS-Engram-Q3_K/*.gguf" --local-dir "$DEPLOY/downloads"
ln -s "$DEPLOY/downloads/IQ2_XXS-Engram-Q3_K" "$DEPLOY/model"
```

<details>
<summary><strong>First install only — create the Linux data files</strong></summary>

Run this once in a fresh deployment with the shards in place. It uses QALT's CPU packer to build the 6.32 GB shared base, tokenizer, Engram metadata and direct-read map. It copies the verified release files and wraps the original HOT1 expert IDs in a LIN1 header. The size manifest records the local shards, so verify downloads against their publisher before packing.

```bash
PYTHONPATH=src python3 - "$DEPLOY" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path
import install_1214 as assets
import pack_deepseek as pack

root = Path(sys.argv[1]).resolve()
assets.install(assets.ROOT, verify=True)
paths, md, eg, entries, groups = pack.inspect(root / "model")
if eg["kind"] != 11 or len(groups) != 40 or "1214-GSQ-RCO-IQ2_XXS-Engram-Q3_K" not in paths[0].name:
    raise ValueError("Expected DeepSeek 1214 IQ2_XXS with Q3_K Engram")
data = root / "qalt-data"
data.mkdir()
with (root / "files.json").open("x") as f:
    json.dump({p.name: {"size": p.stat().st_size} for p in paths}, f)
pack.core(data / "base.5090v24", entries, 40, 384)
pack.tokenizer(md, data / "tokenizer")
(data / "engram.bin").write_bytes(pack.metadata(md, eg["rows"]))
(data / "eg.json").write_text(json.dumps(dict(eg, name=Path(eg["name"]).name)))
with (data / "map.txt").open("w") as f:
    for group in groups:
        sizes, offsets, total, _ = pack.geometry(group, 384, 50)
        print(total, 384, file=f)
        for offset, size, tensor in zip(offsets, sizes, group):
            print(offset, size, tensor[4], tensor[3].name, file=f)
(data / "eagle").mkdir()
with (root / "G16-SHA256SUMS").open("x") as f:
    for name, (_, digest) in assets.FILES.items():
        target = data / name.removeprefix("models/")
        shutil.copyfile(assets.ROOT / name, target)
        print(digest, target.relative_to(root), sep="  ", file=f)
ids = (data / "hot_experts_general.bin").read_bytes()[36:]
(data / "g16.rank").write_bytes(b"LIN1" + hashlib.sha256(ids).digest() + ids)
PY
```

</details>

## Build and run

Set `CUDA_HOME` to your toolkit. Keep the same `DEPLOY` for staging and launching. The last command starts inference.

```bash
export CUDA_HOME=/usr/local/cuda-13.2
python3 linux3090/check_isolation.py
python3 linux3090/stage.py "$DEPLOY"
python3 linux3090/run.py "$DEPLOY" --check
python3 linux3090/run.py "$DEPLOY"
```

## Engine options

Wave 2 reached **48.35 tok/s** on a clean system and **37.02 tok/s** in `exact`. A separate Wave 3 run with the three defaults reached 36.28 tok/s in fast mode. See the [cache-controlled ablation and memory guidance](../docs/LINUX_MULTIGPU.md#measured-decode-speed).

Wave 3 turbo is the default. It splits the output projection across both cards in dual mode and supports native EAGLE draft chains. It distributes expert work across both GPUs, uses pinned host copies for misses and dynamically admits frequently used experts. Staging validates the pinned sources, applies speed.diff and turbo.diff in a temporary copy, builds for sm_86 and refuses to replace an existing engine. Add `--source-only` to skip compilation. The read-only turbo check validates the model layout, rank, tokenizer and library ABI without starting inference. Normal runs need exclusive GPU capacity. Leave the Windows launcher unchanged.

Fast mode uses full prefill, a 0.60 threshold and fixed EAGLE depth 1 with the matching weights. Use `--adaptive-eagle` for variable depth up to 3 on unfamiliar or longer workloads. Use `--mtp` to set the cap or `--no-adaptive-eagle` to select fixed depth. With `--jsonl`, provide one object per line with `prompt`, optional `n`, and optional boolean `adaptive` overriding the CLI. Omit `mtp` to follow the request's depth policy. Fast mode accepts `--ram-tau` or the JSONL field `ram_tau` from 0.35 to 0.70 (default 0.55). Exact mode disables speculation and requires full prefill.

Dual defaults enable only `route_graph`, `packed_draft` (with speculation) and `split_head`. Cache and audit start with all three off. Set `QALT_SPLIT_HEAD=0` before opening to keep the local layout. Each flag accepts a boolean JSONL override or an uppercase `QALT_` environment key set to 0, 1 or auto. The other flags are `graph_d2h` (requires route graph), `shared_graph`, `fixed_mmq`, `fused_ffn`, `early_send`, `sort_anchors` and `draft_chain`. Request options override environment settings subject to engine eligibility.

Automatic pinning caps expert memory at 88,064 MiB (86 GiB) and reserves 24 GiB of available memory when sizing it. Only consider `--pin-mib 98304` on a freshly booted idle host with enough free RAM. Overriding the cap can trigger the OOM killer.

The older engines remain independent. Speed distributes experts, and split assigns layers 0–19 and 20–39 to separate cards.

```bash
python3 linux3090/stage.py "$DEPLOY" speed
python3 linux3090/stage.py "$DEPLOY" split
python3 linux3090/run.py "$DEPLOY" speed --check
python3 linux3090/run.py "$DEPLOY" split --check
python3 linux3090/run.py "$DEPLOY" speed --route dual
python3 linux3090/run.py "$DEPLOY" split --route overlap
```

## Windows verification

This add-on changes zero Windows or RTX 5090 runtime or build files. From a full clone, run `python3 linux3090/check_isolation.py`. Against `cd3529e`, it checks 27 Linux additions, allows only the three public documentation edits and `.gitignore`, compares all 139 protected upstream files byte for byte and verifies the source manifest.

Use the helper from the Linux-enabled clone to check a separate Windows installation. In PowerShell, point `$Stock` to the actual single-GPU installation. Save a new manifest outside both folders before introducing the add-on, then compare after the change.

```powershell
$Stock = 'C:\QALT'
$Before = Join-Path $env:TEMP 'qalt-5090-before.json'
python .\linux3090\verify_single.py "$Stock" --save "$Before"
# After adding the module, before running inference
python .\linux3090\verify_single.py "$Stock" --compare "$Before"
```

This checks the installed launcher, DLL, settings and source files. For a performance regression test, run the original qalt.cmd before and after with the same weights, inputs, power mode, context, sampling, EAGLE, warmups and cache state. Compare output, time to first token and total decode steps divided by total decode seconds over repeated trials. Linux file checks alone cannot establish Windows performance.

The source license and original ggml notices are preserved in the staged copy.
