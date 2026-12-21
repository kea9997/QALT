# QALT Glimmer for dual RTX 3090

Experimental, single-request text inference for the original Muse Glimmer 1.5 30B INT4 QAT safetensors and optional matching DFlash-2 assistant. This module is independent of the Mistral Nano worker. It does not stop other servers, download weights or bind a port. Reserve both GPUs before running the commands below.

## Build and run

Tested on Linux with two 24 GiB RTX 3090s, CUDA 13.2, PyTorch 2.14.0+cu132, safetensors and a Transformers tokenizer compatible with the model's chat template. The CUDA build targets SM86 and needs the CUB headers shipped with CCCL. Set MODEL and ASSISTANT to trusted local model directories. Run from the QALT root.

```sh
export CUDA_HOME=/usr/local/cuda
export CUDA_DEVICE_ORDER=PCI_BUS_ID
bash glimmer/build.sh
python -m glimmer --model "$MODEL" --assistant "$ASSISTANT" --check \
  --prompt "Calculate 39+52. Reply only with the number."
```

Omit the assistant for ordinary greedy generation. Use stdin for a private prompt. Output statistics include internal reasoning tokens and exclude model loading. The first generation includes CUDA graph setup. The context budget defaults to 131,072 tokens including the prompt and output. The default generation limit is 2,048. Use `--limit` to change it. The chat template defaults here to low reasoning. A missing final answer is reported as an error.

## Implementation

* QALT reads the original fractional INT4 safetensors in groups of 256. It packs signed nibbles for SM86 integer Tensor Cores. During short verification passes the target and draft both use four 4-bit planes per activation (16 bits). Group maxima determine the activation scales. Integer dot products are rescaled into FP32. Target residuals stay in FP32. The FFN gate and up projections share activation loads.
* The first GPU owns 24 layers and the assistant. The second owns 28 layers. Two pinned slots and separate transfer streams overlap 2,048-token prefill chunks. P2P access is optional. For sequential prefill use `--serial`.
* During 16-node tree verification each stage delegates 20 of the 78 FFN groups to the other GPU. The host stages an FP16 block and one FP32 partial sum in pinned buffers. The local GPU adds the remaining three sums in the original order. Both copies of the vocabulary head work on disjoint ranges. Only the best candidates come back. All helper buffers stay allocated across graph replays. Use `--stage-only` or `parallel=False` to disable both kinds of sharding. Pass `--split 26` as well for the previous layer placement.
* The draft consumes the outputs of zero-based target layers 1, 13, 25, 37 and 49. Its top-16 candidates are scored conditionally on the predecessor. The CPU selector builds a 16-node tree using the candidate logits and suffix matches in the current request. Each node attends to its ancestors and itself. The target picks the next token at each visited node. QALT commits only the matching path and reorders the corresponding KV slots and hidden states.
* Up to a prefix length of 8,192 tokens, the SM86 tree kernel shares each KV tile across four candidate rows. Beyond that, QALT uses Flash Attention over the common prefix, then merges the branch and sliding-window boundary using the prefix log-sum-exp. KV data stays in FP16.
* Torch supplies allocation, graph capture and ATen Flash Attention. Large prefill projections use cuBLAS. When enough VRAM is available, QALT caches up to 6 GiB of expanded matrices per GPU, reserving 5 GiB for workspaces at allocation time. Set `prefill_cache=False` to disable it. The private ATen interface can change with PyTorch versions.
* Text only, one sequence at a time. No vision, sampling or shared KV cache. Use an exclusive process per configuration and keep its captured graphs alive. The first generation pays capture costs. Near-tied logits may change with numerical precision and reduction order. The draft cannot bypass target verification.

## Checks and controls

Use a fresh process for each check. Run `python -m glimmer.check_parallel` to compare sharded FFNs and vocabulary selection with unsplit references after graph capture and cache eviction. Run `python -m glimmer.check` to exercise packing, expansion, projections, fused SwiGLU and windowed attention against references on both GPUs. Use the same input IDs in each comparison and warm each graph shape. The returned generation speed excludes the first token. It includes device synchronization to read token IDs.

- `Glimmer(..., bits=0, draft_bits=0)` selects the original FP16 projection kernels for comparison. Use `bits=12` only for a separate target precision experiment. Precision settings do not change the files on disk.
- `engine.generate(ids, limit, width=1)` disables speculation. For a chain control use `branching=False`. The selector temperature only ranks proposal branches. Target token selection is greedy.
- For prefill comparison, toggle `engine.pipeline`. Avoid timing repeated prefixes from a separate serving engine without recording its cache hits.

## Attribution

The INT4 multiply in [planes.cu](planes.cu) and the probability model in [selector.inc](selector.inc) adapt [Glimmer Turbo 7d71493](https://github.com/NevermindNilas/glimmer-turbo/tree/7d7149360e64ade0dd919fd7e1ec465db81f83af). Both files include the upstream MIT notice. The implementation reads the QALT scale and offset tensors directly and runs without a llama.cpp server or GGUF conversion. Model weights and their licenses are separate.
