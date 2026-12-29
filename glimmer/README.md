<a id="qalt-glimmer-for-dual-rtx-3090"></a>

# QALT Glimmer on one or two RTX 3090s

With **QALT v1.12.0**, a single RTX 3090 (Linux, SM86 INT4) achieved **full speed and feature parity** with the RTX 5090 Laptop (Windows, SM120 NVFP4) in our Glimmer tests. **SM86 INT8 Tensor Core prefill** reached **2,899.8 tok/s at 4K (+62.4%)** and **2,779.6 tok/s at 16K (+60.2%)**.

On Linux, use the [single-GPU API](#single-gpu-api) for Muse Glimmer 1.5 30B INT4 QAT + DFlash-2 on one 24 GB RTX 3090, or the [CLI](#command-line-inference) for greedy generation on one or two GPUs. Both Meta’s stock INT4 and `electroglyph/Muse-Glimmer-1.5-30B-INT4-uncensored` are supported. For Windows, see the [NVFP4 guide](../docs/G16.md).

## Live measurements and cache lifetime

During a batch, `/metrics` reports the sum of the active lanes' decode rates, each measured from its first token. A finished lane is recorded immediately. Average first-token time includes waiting for other lanes after admission. Prefill throughput counts only time spent processing the prompt. Probes labelled `soak` are excluded from request history and speed averages.

Sleep and unload reset per-load performance history while preserving lifetime token usage. Sleep can retain weights and KV in RAM. Reset KV clears session prefixes even in standby and leaves warm weights available. A full unload releases both.

## Build and run

Run from the QALT root on Linux with CUDA 13.2, the CCCL CUB headers, PyTorch 2.14.0+cu132, safetensors, Pillow for vision and a Transformers tokenizer compatible with Glimmer's chat template. Set `MODEL` to the original INT4 QAT safetensors, Pillow for vision and tokenizer directory and `ASSISTANT` to the matching INT4 DFlash-2 directory. Replace the example paths before building.

```bash
export MODEL=/path/to/INT4
export ASSISTANT=/path/to/INT4-assistant
export CUDA_HOME=/usr/local/cuda
export CUDA_DEVICE_ORDER=PCI_BUS_ID
bash glimmer/build.sh
```

### Single-GPU API

Use `--device 0` on a single-card host. The example below selects the second visible CUDA device and leaves GPU 0 free.

```bash
export QALT_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python -m glimmer.local_api --backend int4 --device 1 --ctx 262144 --port 18090 --dashboard-port 8089 --idle 0 --smart-unload \
  --model "$MODEL" --assistant "$ASSISTANT"
```

Connect to `http://127.0.0.1:18090/v1` with `QALT_API_KEY` as the bearer token and `muse-glimmer-1.5-30b-int4` as the model ID. The Linux dashboard runs at `http://127.0.0.1:8089/`.

- Add `--preload` to load the weights at startup. Use `--no-auth` only with a trusted loopback proxy. Otherwise set a random ASCII key of at least 24 characters.
- `--idle 0` disables the idle timeout. On Linux, `--smart-unload` watches for competing compute jobs on the selected GPU.
- Check `GET /health` for the active device and context and `GET /metrics` for runtime statistics. On a two-card host, `POST /v1/vram` with `{"peer":true}` reports free memory on the peer. Glimmer allocates no weights or KV there.

**Memory at 262K.** The 39 local layers use bounded 4K sliding KV rings. The 13 global layers retain 262K FP16 KV. The target and assistant share `lm_head`. Together they used **20.9–21.6 GiB** on one 24 GiB card.

**Measured generation speed.** FP16 target sampling ran on the GPU with CUDA graph replay, `temperature=0.5`, `top_p=0.95` and `top_k=64`. Fixed-seed checks reproduced the same tokens in 100% of the tested runs. The card ran at 52–55°C with the fan at 61%.

| Workload | Decode with DFlash-2 |
|---|---:|
| Math reasoning · `effort=high` | **247–252 tok/s** |
| Python coding | **211.8 tok/s** (5.04× vs. 42.0 tok/s without DFlash-2) |
| Korean SSE streaming | **144–150 tok/s** |

The INT4 API supports GPU prefix reuse and these generation controls.

- `DraftPolicy` adapts to recent acceptance with `"draft_mode":"auto"`. Use `"on"` or `"off"` to force drafting on or off with the assistant loaded.
- `AnswerBudget` reserves 4,096 tokens for the final answer on standard long requests with output limits of at least 32K. `NumberGrammar` constrains supported numeric answers.
- `RepeatTokenGuard` and `PhraseLoopGuard` detect repeated tokens and phrases. A phrase loop during private reasoning can trigger recovery into the final answer. `StopSequenceFilter` keeps stop strings out of streamed text.

#### Glimmer feature parity on a single RTX 3090

Both GPUs support 262K context, GPU sampling, generation guards and the dashboard. On a two-card host, use `--device 1` to run Glimmer on one RTX 3090 and leave GPU 0 entirely free.

- **On-demand local vision** uses a 50-layer BF16 ViT (`glimmer/vision_sm86.py`) that streams 1,309 tensors from `model-00004-of-00004.safetensors` only when needed. Send a base64 data URL in an OpenAI `image_url` part. Image encoding and the answer took **1.06 s** end to end (305.3 tok/s decode), with **0.0 MiB** of permanent vision VRAM.
- **Warm Sleep and persistent `HostPrefix`** (`glimmer/sm86_warm.py`) reduced VRAM use from **20,784 to 764 MiB** during sleep. Wake from host RAM took **1.44 s**. Restoring the KV cache for **1,990/2,006** tokens took **19.5 ms** with a 4 GiB LRU budget.
- **`KO-DFlash2`** increased Korean prose speed by **8.8%** (125.19 → 136.22 tok/s). The output matched the stock assistant token for token (**768/768**, 100% lossless).

To try the Korean drafter, stop the stock server and keep `MODEL` and `QALT_API_KEY` set. The first command converts the 83-tensor Apache-2.0 patch to SM86 fractional INT4. The second starts the API with the converted assistant.

```bash
python -m glimmer.apply_ko_dflash2 --format int4
python -m glimmer.local_api --backend int4 --device 0 --ctx 262144 --model "$MODEL" \
  --assistant ko --port 18090 --dashboard-port 8089 --warm-sleep --host-prefix-mib 4096
```

The converter looks for `~/.local/share/muse-glimmer-15/models/INT4-assistant` first, then `models/INT4-assistant`. For a custom location, add `--stock-dir "$ASSISTANT" --out-dir "$PWD/ko-int4"` to the conversion command and replace `--assistant ko` with `--assistant "$PWD/ko-int4"`.

#### RTX 3090 vs RTX 5090 Laptop

We ran Muse Glimmer 1.5 30B INT4 QAT with `KO-DFlash2` (`--assistant ko`) on one 24 GB RTX 3090. Here’s how **SM86 INT8 Tensor Core prefill** changed throughput on that card.

| Input | Before (tok/s) | INT8 (tok/s) | Speedup |
|---|---:|---:|---:|
| 4K | 1,785.5 | **2,899.8** | **+62.4%** |
| 16K | 1,735.6 | **2,779.6** | **+60.2%** |

The RTX 3090 reached the high end of the RTX 5090 Laptop’s 4K range (2,400–2,850+ tok/s) and matched its speed at 16K. The default `QALT_SM86_INT8_PREFILL=all` keeps attention in layers `0..3` in exact FP16, following G16’s `bf16-first` approach. Before starting the server, set `QALT_SM86_INT8_PREFILL=mlp` to use INT8 only for the MLP or `QALT_SM86_INT8_PREFILL=0` to disable INT8 prefill.

Both GPUs ran the same prompts. **Pooled decode** is the total generated tokens divided by total decode time (tok/s).

| Workload | RTX 3090 · SM86 INT4 QAT | RTX 5090 Laptop · SM120 NVFP4 | RTX 3090 relative to Laptop |
|---|---:|---:|---:|
| `fresh100` · 100 prompts · `low`, `T=0` | **189.20** | 169.09 | **+11.9%** |
| `fresh100` · exact checks | **19/19** | **19/19** | 100% on both |
| [v1.9.2](../docs/G16.md#v192-measurements) · 6 cases · `auto` | **198.89** | 204.59 | 97.2% |
| [v1.9.2](../docs/G16.md#v192-measurements) · 6 cases · `off` | **49.17** | 41.32 | +19.0% |

On the RTX 3090, **98/100** `fresh100` prompts stopped naturally. Total runtime fell from **199.92 s to 149.88 s**, saving 50.0 s. Peak readings were 62°C, 68% fan speed and 299 W. In the six-case `auto` run, `tool` reached **393.4 tok/s** and `ko_think` reached **218.8 tok/s**.

### Command-line inference

Use `--single-gpu` with `--lead-gpu` to select one card. For two cards, omit `--single-gpu` to split the layers. The optional [TP52 verifier](#optional-tensor-parallel-verifier) requires both GPUs.

```bash
# One GPU
python -m glimmer --single-gpu --lead-gpu 0 --ctx 262144 --model "$MODEL" --assistant "$ASSISTANT" \
  --prompt "Calculate 39+52. Reply only with the number."

# Two GPUs
python -m glimmer --model "$MODEL" --assistant "$ASSISTANT" --check \
  --prompt "Calculate 39+52. Reply only with the number."
```

Omit the assistant for ordinary greedy generation. Use stdin for a private prompt. Output statistics include internal reasoning tokens and exclude model loading. The first generation includes CUDA graph setup. The context budget defaults to 131,072 tokens including the prompt and output. The default generation limit is 2,048. Use `--limit` to change it. The chat template defaults here to low reasoning. A missing final answer is reported as an error.

## Windows NVFP4 prompt memory and API compatibility

Prompt chunks still default to a maximum of 4,608 tokens. When the memory estimate is too high, automatic sizing tries 4,096, 3,072, 2,048 and 1,024 before the 512-token path. An explicit chunk size is not silently changed. This is a preflight estimate, not a guarantee against a later allocation failure.

The ordered attention and feed-forward passes reuse one workspace. With the default chunk, 262,144-token context and sparse attention disabled, this saves 181.5 MiB of scratch and 52 MiB of unused sparse bounds. Non-final prefix chunks still write every layer's KV and all five draft taps. Only the final layer's unused work after the KV write is skipped.

In the chat API a normally terminated empty message to a declared zero-argument tool can represent an empty object. The shortcut rejects unknown tools, incomplete generations and schemas with parameters. Repeated ATEM closing tags in a private draft can trigger the existing text-only recovery path. JSON object keys must be unique, including in serialized tool arguments from earlier messages.

These optimizations were evaluated against [Basalt 0.12.0](https://github.com/jesdga95/basalt/releases/tag/v0.12.0). The QALT implementation uses its own CUDA paths. It does not require a Basalt installation.

## Implementation

The placement and pipeline details below describe the default dual-GPU CLI configuration.

* QALT reads the original fractional INT4 safetensors in groups of 256. It packs signed nibbles for SM86 integer Tensor Cores. During short verification passes the target and draft both use four 4-bit planes per activation (16 bits). Group maxima determine the activation scales. Integer dot products are rescaled into FP32. Target residuals stay in FP32. The FFN gate and up projections share activation loads.
* GPU 1 owns the assistant and the first 36 target layers during generation. GPU 0 owns the last 16. These are CUDA ordinals after any visibility remapping. Set `--lead-gpu` and `--split` to change placement.
* With the parallel assistant, prompts longer than one 2,048-token chunk default to a 32/20 pipeline. Two copy streams overlap transfers through pinned slots without requiring peer access. Four replicated layers transfer only their valid KV ranges to GPU 1 before generation. The layer-24 residual normalization keeps its original reduction order. Use `--prefill-split` for a custom split or `--serial` to disable the pipeline.
* The gate/up projection and down projection have separate partitions during 16-node verification. On the second stage the lead computes 22 of 78 gate groups. It returns two of those as activated FP16 columns through a separate stream while computing the first of four FP32 down-projection accumulators from the other 20 groups. The owner consumes the columns in the original order, computes the other three accumulators and restores the original sum. Set `--gate-groups` from 0 to 16 to control how many extra groups are sent back. The lead processes its own stage alone by default. Use `--helper-layers` to delegate work on its final layers.
* The verifier scores the first 102,400 vocabulary entries on the second stage and the remaining 99,648 on the lead. Each side needs just one winner per row, with ties going to the smaller token ID. The assistant keeps its separate top-16 path. Use `--stage-only` to disable both FFN and vocabulary sharding. To reproduce the previous layer and FFN placement use `--split 32 --prefill-split 32 --gate-groups 0`. Rebuild the CUDA library after updating.
* The assistant normalizes 40 heads together. The draft cache kernel rotates queries and keys, then writes K/V pairs to the current slots. In the commit pass, all five layers share one launch over their 40 KV heads. FP32 product rounding follows the reference. The projections for committed target features and proposed tokens remain separate.
* The assistant uses a fused two-tap convolution and an 8,192-slot KV cache per layer. The output convolution rounds to FP16 before the FP32 residual addition. When this conversion would overflow, it retains the FP32 sum for that element. Sliding by 4,096 slots retains the full 2,048-token local window. This bound applies only to the assistant. The CLI target context defaults to 131,072 tokens and supports up to 262,144.
* The draft consumes the outputs of zero-based target layers 1, 13, 25, 37 and 49. Its top-16 candidates are scored conditionally on the predecessor. The CPU selector builds a 16-node tree using the candidate logits and suffix matches in the current request. Each node attends to its ancestors and itself. The target picks the next token at each visited node. QALT commits only the matching path and reorders the corresponding KV slots and hidden states.
* During 16-node verification, each second-stage feature tap starts its own FP16 copy to the draft GPU. Separate streams transfer through reusable pinned memory while later target layers run. The verification stream joins these copies before either vocabulary path. Each graph assumes a single in-flight request.
* For 16-bit activations, the small 6,656 and 8,704 output projections use two tiles per block on SM86. A fused attention gate rounds to FP16 before packing the activation planes. The four-way FP32 reduction order and target weights stay unchanged.
* The CPU selector keeps a bounded heap for the 15 expansion steps. Starting at depth seven, it increases the estimator's entropy feature by 0.7 and scales the branch priority by 1.05. This is a proposal heuristic. As with any change to the tree, different numerical groupings can change a near-tied target score.
* Up to a prefix length of 8,192 tokens, the SM86 tree kernel shares each KV tile across four candidate rows. Beyond that, QALT uses Flash Attention over the common prefix, then merges the branch and sliding-window boundary using the prefix log-sum-exp. KV data stays in FP16.
* Torch supplies allocation, graph capture and ATen Flash Attention. Large prefill projections use cuBLAS. When enough VRAM is available, QALT caches up to 6 GiB of expanded matrices per GPU, reserving 5 GiB for workspaces at allocation time. Set `prefill_cache=False` to disable it. The private ATen interface can change with PyTorch versions.
* The CLI processes one text sequence at a time with greedy decoding. Use the API for GPU sampling and prefix reuse. Use an exclusive process per configuration and keep its captured graphs alive. The first generation pays capture costs. Near-tied logits may change with numerical precision and reduction order. The draft cannot bypass target verification.

## Checks and controls

Use a fresh process for each check. Run `python -m glimmer.check_parallel` to compare sharded FFNs and vocabulary selection with unsplit references after graph capture and cache eviction. The same check compares gated attention packing with the two-step reference and replays feature transfers in both directions. Run `python -m glimmer.check` to exercise packing, expansion, projections, residual normalization, draft convolution, fused SwiGLU and windowed attention against references on both GPUs. Use the same input IDs in each comparison and warm each graph shape. The returned generation speed excludes the first token. It includes device synchronization to read token IDs.

- `Glimmer(..., bits=0, draft_bits=0)` selects the original FP16 projection kernels for comparison. Use `bits=12` only for a separate target precision experiment. Precision settings do not change the files on disk.
- `engine.generate(ids, limit, width=1)` disables speculation. For a chain control use `branching=False`. The selector temperature only ranks proposal branches. Target token selection is greedy.
- For prefill comparison, toggle `engine.pipeline`. Avoid timing repeated prefixes from a separate serving engine without recording its cache hits.

## Verification on SM86

For a 16-row verification pass, INT4 Tensor Core instructions multiply signed weights by activation planes. The top plane is signed. The other planes are unsigned. Independent integer accumulators allow the GPU to issue work on two bytes or four nibbles before recombining their sums. The worst absolute dot product for a 256-element group is bounded by 256 × 8 × 32768, within int32. The kernel combines these terms before applying FP32 scales and offsets. The four warp sums still reduce in their original order. The vocabulary projection keeps its original dependency chain. The code preserves the 12-bit control.

## Offline candidate projection experiments

The default assistant uses its original weights. For a local experiment, reserve an idle GPU and prepare a UTF-8 text file with distinct prompts, one per line. Keep training and validation topics separate and reserve a third set for end-to-end comparison. These commands require new output directories. The trace files contain input and output token IDs and activations. Keep them private and use only trusted local files.

```sh
python -m glimmer.distill capture "$MODEL" prompts.txt "$ASSISTANT" traces --device 1
CUDA_VISIBLE_DEVICES="" python -m glimmer.distill fit updates "$ASSISTANT" traces --split 30
```

With 36 prompts this trains on the first 30 and evaluates the remaining six on CPU. The capture limit is 288 generated tokens per input at 8K context. Training uses the frozen model's own greedy continuations, restricted to transitions covered by the candidate sets. It fits a rank-8, rank-32 or diagonal correction to the assistant's 256-channel conditional projection. Each checkpoint contains a small additive matrix. Training features and both codebooks use FP16 rounding. The replay counts covered path tokens at fixed starting positions. Actual inference can select different positions and differs in rounding.

For an isolated A/B test, instantiate a fresh engine and use the following snippet once before calling generate.

```python
from glimmer.distill import folded_projection

engine.draft.rank.copy_(folded_projection(engine.draft.rank, "updates/delta-32-1.safetensors"))
```

No update loads automatically. Evaluate a fresh baseline and candidate on identical input IDs. Check full output IDs, accepted tokens, end-to-end speed and GPU power before using any candidate. The target still verifies every proposed token, but changed tree shapes can change numerical rounding and greedy outputs.
## Optional tensor parallel verifier

Use a separate process with the matching assistant. This experiment preserves the existing prefill pipeline and only distributes the linear projections of 16-node DFlash-2 verification. The residual, KV state, attention softmax and normalization stay on each layer's owner. A layer can use both GPUs regardless of where its residual lives. The two stages still run in order and keep full weights locally for prefill.

```sh
bash glimmer/build.sh
python -m glimmer.check_tp
python -m glimmer --model "$MODEL" --assistant "$ASSISTANT" --lead-gpu 1 --split 40 --prefill-split 32 --tp52 full --tp-groups 4 --ctx 131072 --prompt "Explain GQA in two sentences."
```

| Mode | Work shared by the two GPUs in each of 52 layers |
| --- | --- |
| `full` | Q, K, V, attention gate and O output rows, MLP gate and up rows and the corresponding down-projection K groups |
| `overlap` | Tail of the attention gate in parallel with local attention, plus FFN sharding |
| `ffn` | FFN sharding only, with local attention |
| Omit `--tp52` | The original stage placement and helper settings |

For the lead stage, `--tp-groups` selects 1–20 out of 78 groups of 256 hidden channels. Below 20, the full mode assigns the first groups of accumulator lane zero to the peer. The peer returns an FP32 seed and the owner resumes the same lane in its original order. The other modes transfer the activated tail in FP16 and perform the down projection on the owner. At 20 groups the peer computes lane zero in full. The second stage uses the existing asymmetric FFN split. The default group count is eight. The FFN-only measurement used `--split 42 --tp-groups 8`.

All exchanges use pinned host buffers. The stream producing the input forks the transfer and waits for the receive event before consuming a shard. The host buffers are reused after the join. Use a single request per engine. Extra traffic can increase GPU activity and slow generation. Check the local power and thermal readings before enabling any mode. Single-GPU inference, stage-only mode, alternate precision and manual helper-layer overrides are incompatible with TP52. Chain decoding and tiny end-of-context tails use the original path.

## Attribution

The INT4 multiply in [planes.cu](planes.cu) and the probability model in [selector.inc](selector.inc) adapt [Glimmer Turbo 7d71493](https://github.com/NevermindNilas/glimmer-turbo/tree/7d7149360e64ade0dd919fd7e1ec465db81f83af). Both files include the upstream MIT notice. The implementation reads the QALT scale and offset tensors directly and runs without a llama.cpp server or GGUF conversion. Model weights and their licenses are separate.

### Token usage and live activity

Open [Token usage](http://127.0.0.1:8089/#usage) on the dashboard to compare today, the last seven local calendar days, and all recorded requests. Local throughput includes the full input and generated output. Reused input is the subset of prompt tokens served from cache, counted once. Optional USD rates per million fresh input, cached input, and output tokens stay in this browser. The API equivalent is an estimate. Actual paid API usage and savings are unknown.

With `--dashboard-history PATH`, the server keeps daily counts in `PATH.usage.json` without prompts or responses. Unloading the model resets speed measurements and retains these totals. Without a history path, the counters last until the server exits. On Windows, set `QALT_USAGE_TRAY=1` before launching the server to enable a read-only notification icon. Click it to open the usage view.

The flow panel shows active counters or the last completed request. Its bar splits tokens into reused input, fresh input, and output. The layer diagram is a static architecture reference. The engine does not report per-layer timing.
