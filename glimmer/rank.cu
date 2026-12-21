#include <cub/block/block_radix_sort.cuh>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// Exact reduction for the assistant. Keep 16 winners per 4K tile;
// an excluded token already has at least 16 better-scoring neighbours.
constexpr int vocab = 91456;
constexpr int pages = (vocab + 4095) / 4096;
__device__ unsigned ordinal(half f) {
  unsigned b = __half_as_ushort(f);
  if ((b & 32767) == 0)
    b = 0;
  return b ^ (b & 32768 ? 65535 : 32768);
}
__global__ void page_top(const half *logits, int *tmp) {
  using Sort = cub::BlockRadixSort<unsigned, 256, 16>;
  __shared__ typename Sort::TempStorage storage;
  unsigned keys[16];
  int base = blockIdx.x * 4096, tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    int j = tid + 256 * i;
    keys[i] = base + j < vocab
                  ? (ordinal(logits[blockIdx.y * vocab + base + j]) << 12) |
                        (4095 - j)
                  : 0;
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, 0, 28);
  if (tid < 16)
    tmp[(blockIdx.y * pages + blockIdx.x) * 16 + tid] =
        base + 4095 - (keys[0] & 4095);
}
__global__ void final_top(const half *logits, const int *tmp, half *scores,
                          long long *indices) {
  using Sort = cub::BlockRadixSort<unsigned long long, 256, 4>;
  __shared__ typename Sort::TempStorage storage;
  unsigned long long keys[4] = {};
  int tid = threadIdx.x;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    int j = i * 256 + tid;
    if (j < pages * 16) {
      int id = tmp[blockIdx.x * pages * 16 + j];
      keys[i] =
          ((unsigned long long)ordinal(logits[blockIdx.x * vocab + id]) << 18) |
          (262143 - id);
    }
  }
  Sort(storage).SortDescendingBlockedToStriped(keys, 0, 34);
  if (tid < 16) {
    int id = 262143 - (keys[0] & 262143);
    indices[blockIdx.x * 16 + tid] = id;
    scores[blockIdx.x * 16 + tid] = logits[blockIdx.x * vocab + id];
  }
}
extern "C" int rank16(const half *logits, int *tmp, half *scores,
                      long long *ids, int rows, cudaStream_t stream) {
  page_top<<<dim3(pages, rows), 256, 0, stream>>>(logits, tmp);
  final_top<<<rows, 256, 0, stream>>>(logits, tmp, scores, ids);
  return cudaGetLastError();
}
