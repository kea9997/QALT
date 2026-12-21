# QALT Glimmer for dual RTX 3090

Experimental, single-request text inference for the original Muse Glimmer 1.5 30B INT4 QAT safetensors and optional matching DFlash-2 assistant. This module is independent of the Mistral Nano worker. It does not stop other servers, download weights or bind a port. Reserve both GPUs before running the commands below.

## Build and run

Tested on Linux with two 24 GiB RTX 3090s, CUDA 13.2, PyTorch 2.14.0+cu132, safetensors and a Transformers tokenizer compatible with the model's chat template. The CUDA build targets SM86. Set MODEL and ASSISTANT to trusted local model directories. Run from the QALT root.

```sh
export CUDA_HOME=/usr/local/cuda
export CUDA_DEVICE_ORDER=PCI_BUS_ID
bash glimmer/build.sh
python -m glimmer --model "$MODEL" --assistant "$ASSISTANT" --check \
  --prompt "Calculate 39+52. Reply only with the number."
```

Omit the assistant for ordinary greedy generation. Use stdin for a private prompt. Output statistics include internal reasoning tokens and exclude model loading. The first generation includes CUDA graph setup. The context budget defaults to 131,072 tokens including the prompt and output. The default generation limit is 2,048. Use `--limit` to change it. The chat template defaults here to low reasoning. A missing final answer is reported as an error.

## Implementation

* Direct fractional INT4 loading, groups of 256. QALT packs weights for SM86, uses FP16 activations with FP32 accumulation in the custom verification kernel, and keeps FP32 target residuals. Large prefill projections expand one weight matrix at a time for cuBLAS. Torch supplies allocation, graph capture, elementwise operations and ATen Flash Attention. The private ATen interface can change with PyTorch versions.
* 52 target layers split 26 + 26, with two pinned host buffers for overlapped 2,048-token prefill chunks. No P2P requirement. Use `--serial` as the prefill control. During single-sequence generation the two stages run in order.
* DFlash-2 uses five hidden states and a 16-token block. The target verifies the candidate prefix and supplies the next token. Different reduction orders can affect near ties. There is no general bitwise equivalence guarantee.
* Text only. No vision encoder, sampling, tool server, multi-user scheduler, or shared KV cache. Use one engine instance per exclusive session. Do not share an instance across threads.

## Checks

`python -m glimmer.check` compares INT4 expansion, matrix products and causal sliding-window attention with PyTorch references on both devices. For performance tests, warm up both paths and use the same token IDs with `Glimmer.generate(ids, limit, width=1)` and `width=16`. Change `engine.pipeline` to compare prefill modes. Generation speed excludes the first token. The returned timing includes device synchronization when the selected tokens move back to the CPU.
