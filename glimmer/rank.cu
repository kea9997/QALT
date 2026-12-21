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

// Greedy verification only needs one winner per row. Encode a score and
// the inverted token id so lower ids win equal-score ties.
__device__ unsigned long long winner(unsigned long long v) {
  __shared__ unsigned long long leaders[8];
  const auto t = threadIdx.x;
#pragma unroll
  for (int d = 16; d; d >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffff, v, d));
  if (t % 32 == 0)
    leaders[t / 32] = v;
  __syncthreads();
  v = t < 8 ? leaders[t] : 0;
#pragma unroll
  for (int d = 4; d; d >>= 1)
    v = max(v, __shfl_xor_sync(0xffffffff, v, d));
  return v;
}
__global__ void best_page(const half *logits, unsigned long long *tmp, int n) {
  const int base = blockIdx.x * 2048;
  unsigned long long best = 0;
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    int id = base + threadIdx.x + 256 * i;
    if (id < n) {
      unsigned long long key = ordinal(logits[blockIdx.y * n + id]);
      best = max(best, (key << 18) | (262143ULL - id));
    }
  }
  best = winner(best);
  if (threadIdx.x == 0)
    tmp[blockIdx.y * gridDim.x + blockIdx.x] = best;
}
__global__ void best_row(const half *logits, const unsigned long long *tmp,
                         float *out, int n, int np) {
  int t = threadIdx.x;
  auto key = winner(t < np ? tmp[blockIdx.x * np + t] : 0ULL);
  if (!t) {
    int id = 262143 - (key & 262143);
    out[blockIdx.x] = __half2float(logits[blockIdx.x * n + id]);
    out[gridDim.x + blockIdx.x] = float(id);
  }
}
extern "C" int rank_one(const half *logits, unsigned long long *tmp, float *out,
                        int rows, int n, cudaStream_t stream) {
  if (rows != 16 || n < 1 || n > 202048)
    return cudaErrorInvalidValue;
  int np = (n + 2047) / 2048;
  best_page<<<dim3(np, rows), 256, 0, stream>>>(logits, tmp, n);
  best_row<<<rows, 256, 0, stream>>>(logits, tmp, out, n, np);
  return cudaGetLastError();
}
