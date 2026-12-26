// QALT Glimmer. One packed word per lane of an Ampere m16n8k16 B fragment.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <stdint.h>
using U = unsigned;
using H = half2;
using Stream = cudaStream_t;

__device__ inline U word(H a) {
  U x;
  memcpy(&x, &a, 4);
  return x;
}
__device__ inline H pair(U a) {
  H x;
  memcpy(&x, &a, 4);
  return x;
}

// Tile order [N/8, K/32, 8 rows, 4 lane pairs]. Each lane handles
// columns j,j+1 at offsets 0,8,16,24. Preserve all eight nibbles.
__global__ void reorder(const uint8_t *q, U *dst, int K) {
  int lane = threadIdx.x % 32, g = blockIdx.x;
  int i = g * 8 + lane / 4;
  for (int t = threadIdx.x / 32; t < K / 32; t += blockDim.x / 32) {
    const uint8_t *p = q + i * (K / 2) + 16 * t + lane % 4;
    U a = p[0], b = p[4], c = p[8], d = p[12];
    dst[(g * (K / 32) + t) * 32 + lane] = (a & 15) | ((b & 15) << 4) |
                                          ((c & 15) << 8) | ((d & 15) << 12) |
                                          ((a >> 4) << 16) | ((b >> 4) << 20) |
                                          ((c >> 4) << 24) | ((d >> 4) << 28);
  }
}
__device__ inline H decode(U v, H z, H s) {
  H q = pair((v & 0x000f000fU) | 0x64006400U);
  return __hmul2(__hadd2(__hsub2(q, pair(0x64006400U)), z), s);
}
__global__ void expand(const U *q, const H *meta, H *w, int K) {
  int r = blockIdx.x * 8 + (threadIdx.x % 32) / 4;
  for (int t = threadIdx.x / 32; t < K / 32; t += blockDim.x / 32) {
    int k = t * 32;
    H m = meta[r * (K / 256) + k / 256], z = __half2half2(m.x),
      s = __half2half2(m.y);
    U v = q[(blockIdx.x * (K / 32) + t) * 32 + threadIdx.x % 32];
#pragma unroll
    for (int j = 0; j < 4; j++)
      w[r * (K / 2) + k / 2 + threadIdx.x % 4 + 4 * j] =
          decode(v >> (4 * j), z, s);
  }
}
__device__ inline void mma(H a, H b, H c, H d, H e, H f, float *y) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(y[0]), "+f"(y[1]), "+f"(y[2]), "+f"(y[3])
               : "r"(word(a)), "r"(word(b)), "r"(word(c)), "r"(word(d)),
                 "r"(word(e)), "r"(word(f)));
}
// K-split within each CTA, no global partial sums. All rows in a tile
// share the same coalesced reads of the fractional INT4 weights.
template <int NW, bool Single>
__global__ void mat(const U *__restrict__ q, const H *__restrict__ meta,
                    const H *__restrict__ x, half *y, int M, int N, int K) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4,
      i = lane / 4;
  int n0 = blockIdx.x * 8, k2 = K / 2, m0 = blockIdx.y * 16;
  int row = Single ? 0 : min(m0 + i, M - 1);
  int row8 = Single ? 0 : min(m0 + i + 8, M - 1);
  float acc[4] = {0.f};
  for (int t = warp; t < K / 32; t += NW) {
    U v = q[(blockIdx.x * (K / 32) + t) * 32 + lane];
    H m = meta[(n0 + i) * (K / 256) + t / 8], z = __half2half2(m.x),
      s = __half2half2(m.y);
    const H *a = x + row * k2 + t * 16 + j;
    const H *b = x + row8 * k2 + t * 16 + j;
#pragma unroll
    for (int l = 0; l < 2; l++) {
      H lo = decode(v >> (8 * l), z, s), hi = decode(v >> (8 * l + 4), z, s);
      if constexpr (Single) {
        float2 w = __half22float2(lo), u = __half22float2(hi);
        float2 h = __half22float2(a[l * 8]), p = __half22float2(a[l * 8 + 4]);
        acc[0] += w.x * h.x;
        acc[1] += w.y * h.y;
        acc[2] += u.x * p.x;
        acc[3] += u.y * p.y;
      } else
        mma(a[l * 8], b[l * 8], a[l * 8 + 4], b[l * 8 + 4], lo, hi, acc);
    }
  }
  if constexpr (Single) {
    __shared__ float buf[NW][8];
    float x0 = acc[0] + acc[1] + acc[2] + acc[3];
    x0 += __shfl_xor_sync(~0u, x0, 1);
    x0 += __shfl_xor_sync(~0u, x0, 2);
    if (!j)
      buf[warp][i] = x0;
    __syncthreads();
    if (threadIdx.x < 8) {
      float sum = 0;
#pragma unroll
      for (int l = 0; l < NW; l++)
        sum += buf[l][lane];
      y[n0 + lane] = __float2half(sum);
    }
  } else {
    __shared__ float buf[NW][4][32];
#pragma unroll
    for (int l = 0; l < 4; l++)
      buf[warp][l][lane] = acc[l];
    __syncthreads();
    if (warp == 0) {
#pragma unroll
      for (int l = 0; l < 4; l++) {
        float v = 0;
#pragma unroll
        for (int r = 0; r < NW; r++)
          v += buf[r][l][lane];
        int rr = m0 + i + 8 * (l / 2);
        if (rr < M)
          y[rr * N + n0 + 2 * j + l % 2] = __float2half(v);
      }
    }
  }
}
extern "C" int pack4(const uint8_t *q, U *d, int n, int k, Stream s) {
  reorder<<<n / 8, 256, 0, s>>>(q, d, k);
  return cudaGetLastError();
}
extern "C" int unpack4(const U *q, const H *m, H *w, int n, int k, Stream s) {
  expand<<<n / 8, 256, 0, s>>>(q, m, w, k);
  return cudaGetLastError();
}
extern "C" int mm4(const U *q, const H *m, const H *x, half *y, int a, int n,
                   int k, int warps, Stream s) {
  dim3 grid(n / 8, (a + 15) / 16);
#define GO(W)                                                                  \
  if (warps == W) {                                                            \
    if (a == 1)                                                                \
      mat<W, true><<<grid, 32 * W, 0, s>>>(q, m, x, y, a, n, k);               \
    else                                                                       \
      mat<W, false><<<grid, 32 * W, 0, s>>>(q, m, x, y, a, n, k);              \
  }
  GO(2) else GO(4) else GO(8) else return cudaErrorInvalidValue;
  return cudaGetLastError();
}

__device__ inline float warp_sum(float a) {
#pragma unroll
  for (int i = 16; i > 0; i /= 2)
    a += __shfl_xor_sync(0xffffffff, a, i);
  return a;
}
__device__ inline float invrms(float sum, int dim, float eps) {
  __shared__ float parts[8];
  sum = warp_sum(sum);
  if (threadIdx.x % 32 == 0)
    parts[threadIdx.x / 32] = sum;
  __syncthreads();
  float v = warp_sum(threadIdx.x % 32 < 8 ? parts[threadIdx.x % 32] : 0.f);
  __syncthreads();
  return rsqrtf(v / dim + eps);
}
// Post RMS, FP32 residual and the next pre RMS share one block.
__global__ void sandwich(const half *input, float *residual, const float *post,
                         const float *pre, half *output) {
  constexpr int D = 6656;
  int t = threadIdx.x + blockIdx.x * D;
  float reg[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    float a = __half2float(input[t + 256 * j]);
    reg[j] = a;
    ss += a * a;
  }
  float r = invrms(ss, D, 1.e-8f);
  ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    int i = t + 256 * j;
    float a = residual[i] + reg[j] * r * post[threadIdx.x + 256 * j];
    residual[i] = reg[j] = a;
    ss += a * a;
  }
  float u = invrms(ss, D, 1.e-5f);
#pragma unroll
  for (int j = 0; j < 26; j++)
    output[t + 256 * j] = __float2half(reg[j] * u * pre[threadIdx.x + 256 * j]);
}
__global__ void rotate(const half *a, half *query, half *keys, half *vals,
                       const int *pos, const float2 *trig, bool local, int cap) {
  int h = blockIdx.x % 34, r = blockIdx.x / 34, l = threadIdx.x;
  int p = *pos + r;
  const half *v = a + r * 8704 + h * 128;
  float x = v[l], y = v[l + 64];
  __shared__ float z[2];
  float w = warp_sum(x * x + y * y);
  if (l % 32 == 0)
    z[l / 32] = w;
  __syncthreads();
  float s =
      rsqrtf((z[0] + z[1]) * (1.f / 128) + 1.e-5f) * (h < 32 ? 3.87f : 1.f);
  if (local) {
    float2 cs = trig[p * 64 + l];
    float b = x;
    x = cs.x * x - cs.y * y;
    y = cs.x * y + cs.y * b;
  }
  int off = (p % cap) * 256 + (h - 32) * 128;
  half *out = h < 32 ? query + r * 4096 + h * 128 : keys + off;
  out[l] = __float2half(x * s);
  out[l + 64] = __float2half(y * s);
  if (h >= 32) {
    vals[off + l] = v[l + 256];
    vals[off + l + 64] = v[l + 320];
  }
}
__global__ void product(const half *src, const half *value, half *y, int width,
                        bool swiglu) {
  int j = threadIdx.x + blockIdx.x * 256;
  int i = j + blockIdx.y * width;
  float x =
      src[j + blockIdx.y * (swiglu ? width * 2 : 8704) + (swiglu ? 0 : 4608)];
  float b = swiglu ? src[i + (blockIdx.y + 1) * width] : value[i];
  y[i] = __float2half(b * (swiglu ? x : 1.f) / (1.f + __expf(-x)));
}
extern "C" int postnorm(const half *x, float *r, const float *a, const float *b,
                        half *y, int n, Stream s) {
  sandwich<<<n, 256, 0, s>>>(x, r, a, b, y);
  return cudaGetLastError();
}
extern "C" int kv(const half *x, half *q, half *k, half *v, const int *p,
                  const float2 *rot, int n, int local, int cap, Stream s) {
  rotate<<<34 * n, 64, 0, s>>>(x, q, k, v, p, rot, local, cap);
  return cudaGetLastError();
}

// One warp copies a token, 16 bytes per lane per cache. Captured decode
// reads the absolute position on device so the same graph spans many laps.
__global__ void gather_ring(const half *k, const half *v, half *ko, half *vo,
                            int start, int count, int cap, const int *pos) {
  int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= count)
    return;
  if (pos)
    start = *pos - 2047;
  int src = ((start + r) % cap) * 32 + lane, dst = r * 32 + lane;
  reinterpret_cast<uint4 *>(ko)[dst] = reinterpret_cast<const uint4 *>(k)[src];
  reinterpret_cast<uint4 *>(vo)[dst] = reinterpret_cast<const uint4 *>(v)[src];
}

extern "C" int gather_local_kv(const half *k, const half *v, half *ko, half *vo,
                               int start, int count, int cap, Stream s) {
  if (start < 0 || count <= 0 || count > cap)
    return cudaErrorInvalidValue;
  gather_ring<<<(count + 7) / 8, 256, 0, s>>>(k, v, ko, vo, start, count, cap,
                                             nullptr);
  return cudaGetLastError();
}

extern "C" int gather_local_kv_graph(const half *k, const half *v, half *ko,
                                     half *vo, const int *pos, int count,
                                     int cap, Stream s) {
  if (count <= 0 || count > cap)
    return cudaErrorInvalidValue;
  gather_ring<<<(count + 7) / 8, 256, 0, s>>>(k, v, ko, vo, 0, count, cap, pos);
  return cudaGetLastError();
}
extern "C" int mulgate(const half *x, const half *v, half *y, int n, int ff,
                       Stream s) {
  int d = ff ? 19968 : 4096;
  product<<<dim3(d / 256, n), 256, 0, s>>>(x, v, y, d, ff);
  return cudaGetLastError();
}

// Transpose each 16 x 32 activation panel once instead of issuing eight
// separate strided loads for each output tile in the verifier.
__global__ void panel(const U *x, uint4 *out, int rows, int k) {
  int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= k)
    return;
  int r = (t % 32) / 4;
  int at = (t / 32) * 16 + t % 4;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    const U *p = x + (r < rows ? r : 0) * (k / 2) + at + j * 8;
    const U *b = x + (r + 8 < rows ? r + 8 : 0) * (k / 2) + at + j * 8;
    out[(t / 32) * 64 + 32 * j + t % 32] = make_uint4(p[0], b[0], p[4], b[4]);
  }
}
__device__ inline void dot16(uint4 x, H y, H z, float *a) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
               : "+f"(a[0]), "+f"(a[1]), "+f"(a[2]), "+f"(a[3])
               : "r"(x.x), "r"(x.y), "r"(x.z), "r"(x.w), "r"(word(y)),
                 "r"(word(z)));
}
template <int W>
__global__ void verify(const U *__restrict__ q, const H *__restrict__ meta,
                       const uint4 *__restrict__ x, H *y, int rows, int N,
                       int K) {
  int warp = threadIdx.x / 32, lane = threadIdx.x % 32, ng = K / 256;
  float a[4] = {};
  for (int g = 0; g < ng; g++) {
    H m = meta[(blockIdx.x * ng + g) * 8 + lane / 4];
    H z = __half2half2(m.x), s = __half2half2(m.y);
#pragma unroll
    for (int j = 0; j < 8; j += W) {
      int t = g * 8 + j + warp;
      U v = q[(blockIdx.x * (K / 32) + t) * 32 + lane];
      uint4 u = x[t * 64 + lane], b = x[t * 64 + lane + 32];
      dot16(u, decode(v, z, s), decode(v >> 4, z, s), a);
      dot16(b, decode(v >> 8, z, s), decode(v >> 12, z, s), a);
    }
  }
  __shared__ float t[W][4][32];
#pragma unroll
  for (int j = 0; j < 4; j++)
    t[warp][j][lane] = a[j];
  __syncthreads();
  if (warp == 0) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      a[j] = t[0][j][lane];
#pragma unroll
      for (int i = 1; i < W; i++)
        a[j] += t[i][j][lane];
    }
#pragma unroll
    for (int j = 0; j < 2; j++) {
      int r = lane / 4 + 8 * j;
      if (r < rows)
        y[r * (N / 2) + 4 * blockIdx.x + lane % 4] =
            __floats2half2_rn(a[2 * j], a[2 * j + 1]);
    }
  }
}
extern "C" int verify4(const U *q, const H *m, const U *x, H *y, uint4 *tmp,
                       int a, int n, int k, int w, Stream s) {
  if (a < 1 || a > 16)
    return cudaErrorInvalidValue;
  panel<<<k / 256, 256, 0, s>>>(x, tmp, a, k);
#define VERIFY(W)                                                              \
  if (w == W)                                                                  \
  verify<W><<<n / 8, W * 32, 0, s>>>(q, m, tmp, y, a, n, k)
  VERIFY(1);
  else VERIFY(2);
  else VERIFY(4);
  else VERIFY(8);
  else return cudaErrorInvalidValue;
  return cudaGetLastError();
}
__global__ void node_rotate(const half *a, half *query, half *keys, half *vals,
                            const int *pos, const float2 *trig, const int *tree,
                            bool local, int cap) {
  int h = blockIdx.x % 34, r = blockIdx.x / 34, l = threadIdx.x;
  int p = *pos + r;
  const half *v = a + r * 8704 + h * 128;
  float x = v[l], y = v[l + 64];
  __shared__ float z[2];
  float w = warp_sum(x * x + y * y);
  if (l % 32 == 0)
    z[l / 32] = w;
  __syncthreads();
  float s =
      rsqrtf((z[0] + z[1]) * (1.f / 128) + 1.e-5f) * (h < 32 ? 3.87f : 1.f);
  if (local) {
    float2 cs = trig[(*pos + tree[r]) * 64 + l];
    float b = x;
    x = cs.x * x - cs.y * y;
    y = cs.x * y + cs.y * b;
  }
  int off = (p % cap) * 256 + (h - 32) * 128;
  half *out = h < 32 ? query + r * 4096 + h * 128 : keys + off;
  out[l] = __float2half(x * s);
  out[l + 64] = __float2half(y * s);
  if (h >= 32) {
    vals[off + l] = v[l + 256];
    vals[off + l + 64] = v[l + 320];
  }
}

extern "C" int treekv(const half *x, half *q, half *k, half *v, const int *p,
                      const float2 *rot, const int *info, int local, int cap,
                      Stream s) {
  node_rotate<<<34 * 16, 64, 0, s>>>(x, q, k, v, p, rot, info, local, cap);
  return cudaGetLastError();
}
// Merge the shared flash prefix with the valid branch, never siblings.
// Each lane owns four dimensions. A variable-length local window on
// row r omits r-depth entries at its left edge. Restore those here.
__global__ void join_tree(const half *q, const half *k, const half *v, half *a,
                          const float *lse, const int *pos, const int *info,
                          bool local, int stride, int cap) {
  int row = blockIdx.x / 32, h = blockIdx.x % 32, lane = threadIdx.x;
  int p = *pos, depth = info[row], mask = info[row + 16];
  int first = local ? max(0, p + depth - 2047) : 0;
  int end = local ? max(0, p + row - 2047) : 0;
  int index = 4 * lane + 128 * blockIdx.x;
  float high = lse[h * stride + row];
  float val[4], query[4], sum = 1;
#pragma unroll
  for (int j = 0; j < 4; j++) {
    query[j] = q[index + j];
    val[j] = a[index + j];
  }
  // <=16 additional keys in total for a valid tree.
  for (int i = 0; i < 16; i++) {
    if (i >= end - first && !mask)
      break;
    int t;
    if (i < end - first)
      t = first + i;
    else {
      t = p + __ffs(mask) - 1;
      mask &= mask - 1;
    }
    int off = 256 * (t % cap) + 128 * (h / 16) + lane * 4;
    float dot = 0;
#pragma unroll
    for (int j = 0; j < 4; j++)
      dot += query[j] * float(k[off + j]);
#pragma unroll
    for (int j = 16; j; j >>= 1)
      dot += __shfl_xor_sync(0xffffffff, dot, j);
    float s = dot * 0.08838834764831845f, m = fmaxf(high, s);
    float old = __expf(high - m), w = __expf(s - m);
    sum = sum * old + w;
#pragma unroll
    for (int j = 0; j < 4; j++)
      val[j] = val[j] * old + w * float(v[off + j]);
    high = m;
  }
#pragma unroll
  for (int j = 0; j < 4; j++)
    a[index + j] = __float2half(val[j] / sum);
}
extern "C" int tree_join(const half *q, const half *k, const half *v, half *a,
                         const float *lse, const int *pos, const int *info,
                         int local, int stride, int cap, Stream s) {
  join_tree<<<512, 32, 0, s>>>(q, k, v, a, lse, pos, info, local, stride, cap);
  return cudaGetLastError();
}
// One block owns one full K or V cache, so all path reads precede writes.
__global__ void move_path(half **base, const int *caps, const int *path, int n,
                          int start) {
  int cap = caps[blockIdx.x];
  uint4 *kv = reinterpret_cast<uint4 *>(base[blockIdx.x]);
  int r = threadIdx.x / 32, l = threadIdx.x % 32;
  uint4 v;
  if (r < n)
    v = kv[((start + path[r]) % cap) * 32 + l];
  __syncthreads();
  if (r < n)
    kv[((start + r) % cap) * 32 + l] = v;
}
extern "C" int tree_move(half **base, const int *caps, const int *path, int n,
                         int start, int count, Stream s) {
  if (n <= 0 || n > 16 || start < 0)
    return cudaErrorInvalidValue;
  move_path<<<count, 512, 0, s>>>(base, caps, path, n, start);
  return cudaGetLastError();
}
// Each warp consumes sixteen grouped query heads. Four warps share a
// 64-position KV tile. Keep the target's FP16 keys/values and FP32 sums.
constexpr int TILE = 64;
__global__ void gqa_part(const H *q, const H *k, const H *v, float *parts,
                         const int *pos, const int *tree, int win, int splits,
                         int cap) {
  int p = *pos, base = win ? max(0, p - 2047) : 0;
  int start = base + TILE * blockIdx.x;
  if (start >= p + 16)
    return;
  int g = threadIdx.x / 4, b = threadIdx.x % 4,
      r = blockIdx.y * 4 + threadIdx.y;
  int kv = blockIdx.z;
  int depth = tree[r], allowed = tree[16 + r];
  int first = win ? max(0, p + depth - 2047) : 0;
  __shared__ __align__(16) half keys[64][144], vals[64][136];
  for (int i = threadIdx.x + threadIdx.y * 32; i < 1024; i += 128) {
    int token = start + i / 16;
    int at = (token % cap) * 32 + kv * 16 + i % 16;
    reinterpret_cast<uint4 *>(keys[i / 16])[i % 16] =
        token < p + 16 ? reinterpret_cast<const uint4 *>(k)[at]
                       : make_uint4(0, 0, 0, 0);
    reinterpret_cast<uint4 *>(vals[i / 16])[i % 16] =
        token < p + 16 ? reinterpret_cast<const uint4 *>(v)[at]
                       : make_uint4(0, 0, 0, 0);
  }
  __syncthreads();
  float s[8][4] = {};
  const H *x = q + ((r * 32 + kv * 16 + g) * 64 + b);
#pragma unroll
  for (int j = 0; j < 8; j++) {
    H a = x[8 * j], c = x[8 * j + 4], d = x[8 * j + 512], e = x[8 * j + 516];
#pragma unroll
    for (int t = 0; t < 8; t++) {
      H *key = reinterpret_cast<H *>(keys[8 * t + g]) + j * 8 + b;
      mma(a, d, c, e, key[0], key[4], s[t]);
    }
  }
  float hi[2] = {-1.e30f, -1.e30f}, sum[2] = {};
#pragma unroll
  for (int t = 0; t < 8; t++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      int at = start + 8 * t + 2 * b + i % 2;
      bool ok =
          at < p ? at >= first : (at < p + 16 && ((allowed >> (at - p)) & 1));
      s[t][i] = ok ? s[t][i] * 0.1275174308f : -1.e38f;
      hi[i / 2] = fmaxf(hi[i / 2], s[t][i]);
    }
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    hi[i] = fmaxf(hi[i], __shfl_xor_sync(0xffffffff, hi[i], 2));
    hi[i] = fmaxf(hi[i], __shfl_xor_sync(0xffffffff, hi[i], 1));
  }
#pragma unroll
  for (int t = 0; t < 8; t++) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float w = exp2f(s[t][i] - hi[i / 2]);
      s[t][i] = w;
      sum[i / 2] += w;
    }
  }
  int off = (r * 32 + kv * 16 + g) * splits + blockIdx.x;
#pragma unroll
  for (int i = 0; i < 2; i++) {
    sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 2);
    sum[i] += __shfl_xor_sync(0xffffffff, sum[i], 1);
    float *ptr = parts + (off + i * 8 * splits) * 132;
    if (b == 0) {
      ptr[128] = hi[i];
      ptr[129] = sum[i];
    }
  }
  H weights[8][2];
#pragma unroll
  for (int j = 0; j < 8; j++) {
    weights[j][0] = __floats2half2_rn(s[j][0], s[j][1]);
    weights[j][1] = __floats2half2_rn(s[j][2], s[j][3]);
  }
#pragma unroll
  for (int t = 0; t < 16; t++) {
    float z[4] = {};
#pragma unroll
    for (int j = 0; j < 8; j += 2) {
      int h = 8 * t + g, u = 8 * j + 2 * b;
      H v0 = __halves2half2(vals[u][h], vals[u + 1][h]);
      H v1 = __halves2half2(vals[u + 8][h], vals[u + 9][h]);
      mma(weights[j][0], weights[j][1], weights[j + 1][0], weights[j + 1][1],
          v0, v1, z);
    }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      float *row = parts + (off + i * 8 * splits) * 132;
      reinterpret_cast<float2 *>(row)[4 * t + b] =
          make_float2(z[2 * i], z[2 * i + 1]);
    }
  }
}
__global__ void gqa_sum(const float *parts, H *out, const int *pos, int win,
                        int splits) {
  int n = ((win ? min(*pos, 2047) : *pos) + 16 + 63) / 64;
  int l = threadIdx.x, h = blockIdx.x;
  float v[4] = {}, total = 0, hi = -1.e30f;
  int at = h * splits * 132;
  for (int i = l; i < n; i += 32)
    hi = fmaxf(hi, parts[at + i * 132 + 128]);
#pragma unroll
  for (int j = 16; j; j /= 2)
    hi = fmaxf(hi, __shfl_xor_sync(0xffffffff, hi, j));
  for (int i = 0; i < n; i++) {
    const float *x = parts + at + i * 132;
    float w = exp2f(x[128] - hi);
    total += w * x[129];
    float4 a = reinterpret_cast<const float4 *>(x)[l];
    v[0] += w * a.x;
    v[1] += w * a.y;
    v[2] += w * a.z;
    v[3] += w * a.w;
  }
  out[h * 64 + 2 * l] = __floats2half2_rn(v[0] / total, v[1] / total);
  out[h * 64 + 2 * l + 1] = __floats2half2_rn(v[2] / total, v[3] / total);
}
extern "C" int branch_attn(const H *q, const H *k, const H *v, H *y, float *tmp,
                           const int *p, const int *tree, int win, int splits,
                           int cap, Stream stream) {
  gqa_part<<<dim3(splits, 4, 2), dim3(32, 4), 0, stream>>>(
      q, k, v, tmp, p, tree, win, splits, cap);
  gqa_sum<<<512, 32, 0, stream>>>(tmp, y, p, win, splits);
  return cudaGetLastError();
}

// Reproduce the next-layer half input from the FP32 residual when the
// physical stage boundary differs from the original normalization point.
__global__ void resume_norm(const float *r, const float *scale, half *out) {
  const int i = blockIdx.x * 6656 + threadIdx.x;
  float ss = 0.f;
#pragma unroll
  for (int j = 0; j < 26; ++j) {
    float v = r[i + 256 * j];
    ss += v * v;
  }
  float u = invrms(ss, 6656, 1.e-5f);
#pragma unroll
  for (int j = 0; j < 26; ++j)
    out[i + 256 * j] =
        __float2half(r[i + 256 * j] * u * scale[threadIdx.x + 256 * j]);
}
extern "C" int resume_pre(const float *r, const float *scale, half *out,
                          int rows, Stream stream) {
  if (rows <= 0)
    return cudaErrorInvalidValue;
  resume_norm<<<rows, 256, 0, stream>>>(r, scale, out);
  return cudaGetLastError();
}

// Glimmer's two-tap draft convolution. Round both products as in the
// unfused reference before adding the previous row's contribution.
template <bool residual>
__global__ void causal_pair(const half *x, const half *proj, const float *base,
                            void *y, int side) {
  int i = blockIdx.x * 256 + threadIdx.x;
  int r = i / 6656, k = i % 6656, b = side * 2;
  auto p = proj + (r * 4 + b) * 416 + k / 16;
  auto f = base + b * 6656 + k;
  float z = __fmul_rn(__half2float(x[i]), __half2float(p[0]) + f[0]);
  if (r)
    z += __fmul_rn(__half2float(x[i - 6656]), __half2float(p[416]) + f[6656]);
  // Keep the old rounding for every representable value. The output
  // convolution feeds a float residual, so retain outliers in float.
  half h = __float2half_rn(z);
  if constexpr (residual)
    static_cast<float *>(y)[i] = __hisinf(h) ? z : __half2float(h);
  else
    static_cast<half *>(y)[i] = h;
}
extern "C" int draft_pair_residual(const half *x, const half *proj,
                                   const float *base, void *y, int side,
                                   Stream stream) {
  if (side == 0)
    causal_pair<false><<<416, 256, 0, stream>>>(x, proj, base, y, 0);
  else if (side == 1)
    causal_pair<true><<<416, 256, 0, stream>>>(x, proj, base, y, 1);
  else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

// All five layers of committed K/V or a single layer of draft Q/K/V.
// RMS values are produced with the same ATen reduction as the reference.
// Round each product before adding, as in the eager rotary expression.
template <bool commit>
__global__ void draft_store(const float *x, const half *raw, const float2 *trig,
                            const float *weight, const long long *slots,
                            half *cache, half *q, int capacity) {
  int h = blockIdx.x % 40, r = blockIdx.x / 40, i = threadIdx.x;
  int layer = commit ? h / 8 : 0, head = h % 8;
  int base = (40 * r + h) * 128;
  float a = __fmul_rn(x[base + i], weight[h * 128 + i]);
  float b = __fmul_rn(x[base + 64 + i], weight[h * 128 + 64 + i]);
  float2 cs = trig[64 * r + i];
  float lo = __fmul_rn(a, cs.x) - __fmul_rn(b, cs.y);
  float hi = __fmul_rn(b, cs.x) + __fmul_rn(a, cs.y);
  half *dst;
  if (!commit && h < 32) {
    dst = q + (r * 32 + h) * 128;
  } else {
    auto slot = slots[r];
    if (slot < 0 || slot >= capacity)
      return;
    dst = cache + ((2 * layer * capacity + slot) * 8 + head) * 128;
    const int v = commit ? (r * 10 + layer * 2 + 1) * 1024 + head * 128
                         : (48 * r + 40 + head) * 128;
    dst[capacity * 1024 + i] = raw[v + i];
    dst[capacity * 1024 + i + 64] = raw[v + i + 64];
  }
  dst[i] = __float2half_rn(lo);
  dst[64 + i] = __float2half_rn(hi);
}
extern "C" int draft_pack(const float *x, const half *raw, const float2 *trig,
                          const float *w, const long long *slots, half *cache,
                          half *q, int capacity, int n, Stream stream) {
  if (capacity <= 0 || capacity > 8192 || n < 1 || n > capacity)
    return cudaErrorInvalidValue;
  if (q)
    draft_store<false>
        <<<40 * n, 64, 0, stream>>>(x, raw, trig, w, slots, cache, q, capacity);
  else
    draft_store<true><<<40 * n, 64, 0, stream>>>(x, raw, trig, w, slots, cache,
                                                 nullptr, capacity);
  return cudaGetLastError();
}

// Target sampling. Use the same config words, score ordering and draw as
// Blackwell sample_rows. FP16 needs only two radix passes for the raw pool.
// cfg: seed_lo, seed_hi, step, k, FP32 temperature/top_p/penalty bits, history
// length. recent_len is the buffer limit, cfg[7] changes between graph replays.
namespace {
using U64 = unsigned long long;

__device__ __forceinline__ unsigned half_order(half x) {
  unsigned b = __half_as_ushort(x);
  if ((b & 0x7fff) == 0)
    b = 0;
  return b ^ ((b & 0x8000) ? 0xffff : 0x8000);
}

__device__ __forceinline__ U64 score_key(float score, unsigned id) {
  unsigned b = score == 0.f ? 0 : __float_as_uint(score);
  unsigned ordered = (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
  return (U64(ordered) << 32) | ~id;
}

__device__ __forceinline__ U64 splitmix64(U64 x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}

__global__ void sample_rows_fp16(const half *logits, int vocab,
                                 const int *recent, int recent_len,
                                 const unsigned *cfg, int *ids, int *flags) {
  constexpr int threads = 512, warps = threads / 32;
  int row = blockIdx.x, t = threadIdx.x, warp = t / 32, lane = t % 32;
  const half *raw = logits + row * vocab;
  int k = int(cfg[3]);
  float temp = __uint_as_float(cfg[4]), top_p = __uint_as_float(cfg[5]);
  float rep = __uint_as_float(cfg[6]);
  int nr = rep > 1.f ? min(recent_len, int(cfg[7])) : 0;
  int pool = nr ? 256 : k;
  __shared__ int hist[warps][256], totals[256], seen[128];
  __shared__ int need, above;
  __shared__ unsigned threshold;
  __shared__ U64 cand[256];
  __shared__ double probs[256];
  if (t < nr)
    seen[t] = recent[t];
  if (t < 256)
    cand[t] = 0;
  if (!t) {
    ids[row] = 0;
    flags[row] = 0;
    threshold = 0;
    need = pool;
    above = 0;
  }
  __syncthreads();

  // Contiguous warp stripes also give a deterministic token-ID ordering
  // for boundary ties, independent of the scheduling of shared atomics.
  int stripe = (vocab + threads - 1) / threads * 32;
  int begin = stripe * warp, end = min(vocab, begin + stripe);
  for (int shift = 8; shift >= 0; shift -= 8) {
    for (int i = lane; i < 256; i += 32)
      hist[warp][i] = 0;
    __syncthreads();
    bool bad = false, varied = false;
    for (int i = begin + lane; i < end; i += 32) {
      half x = raw[i];
      unsigned ord = half_order(x);
      if (shift) {
        bad |= !isfinite(float(x));
        varied |= ord != half_order(raw[0]);
      }
      if (shift || (ord & 0xff00) == threshold)
        atomicAdd(&hist[warp][(ord >> shift) & 255], 1);
    }
    if (shift && __syncthreads_or(bad)) {
      if (!t)
        flags[row] = 1;
      return;
    }
    if (shift && (!__syncthreads_or(varied) || k < 1 || k > 256 ||
                  !(temp > 0.f) || !isfinite(temp))) {
      if (!t)
        flags[row] = 2;
      return;
    }
    __syncthreads();
    if (t < 256) {
      int sum = 0;
#pragma unroll
      for (int w = 0; w < warps; ++w)
        sum += hist[w][t];
      totals[t] = sum;
    }
    __syncthreads();
    if (!t) {
      int rem = need;
      for (int b = 255; b >= 0; --b) {
        if (totals[b] >= rem) {
          threshold |= unsigned(b) << shift;
          need = rem;
          break;
        }
        rem -= totals[b];
      }
    }
    __syncthreads();
  }

  int eq = pool - need;
  for (int w = 0; w < warp; ++w)
    eq += hist[w][threshold & 255];
  for (int base = begin; base < end; base += 32) {
    int i = base + lane;
    unsigned ord = i < end ? half_order(raw[i]) : 0;
    unsigned ties = __ballot_sync(0xffffffff, ord == threshold);
    int slot = pool;
    if (ord > threshold)
      slot = atomicAdd(&above, 1);
    else if (ord == threshold)
      slot = eq + __popc(ties & ((1u << lane) - 1));
    eq += __popc(ties);
    if (slot < pool) {
      float val = 20.f * tanhf((float(raw[i]) * 0.19611613513818404f) / 20.f);
      for (int j = 0; j < nr; ++j)
        if (seen[j] == i) {
          val = val > 0 ? val / rep : val * rep;
          break;
        }
      cand[slot] = score_key(val, unsigned(i));
    }
  }
  __syncthreads();
  for (int size = 2; size <= 256; size *= 2) {
    for (int stride = size / 2; stride; stride /= 2) {
      int other = t ^ stride;
      if (t < 256 && t < other) {
        U64 a = cand[t], b = cand[other];
        if ((t & size) ? a > b : a < b) {
          cand[t] = b;
          cand[other] = a;
        }
      }
      __syncthreads();
    }
  }

  // Recompute the sorted pool in FP64 for G16's probability calculation.
  if (t < k) {
    int id = int(~unsigned(cand[t]));
    double val = 20.0 * tanh(double(float(raw[id])) * 0.19611613513818404 / 20.0);
    for (int j = 0; j < nr; ++j)
      if (seen[j] == id) {
        val = val > 0 ? val / double(rep) : val * double(rep);
        break;
      }
    probs[t] = val;
  }
  __syncthreads();
  double vmax = probs[0];
  __syncthreads();
  if (t < k)
    probs[t] = exp((probs[t] - vmax) * (1.0 / double(temp)));
  __syncthreads();
  if (!t) {
    double sum = 0, cdf = 0;
    for (int i = 0; i < k; ++i)
      sum += probs[i];
    if (!(sum > 0) || !isfinite(sum)) {
      flags[row] = 2;
      return;
    }
    double inv = 1.0 / sum;
    for (int i = 0; i < k; ++i) {
      probs[i] *= inv;
      cdf += probs[i];
      if (top_p < 1.f && cdf >= double(top_p)) {
        k = i + 1;
        break;
      }
    }
    inv = top_p < 1.f ? 1.0 / cdf : 1.0;
    U64 seed = U64(cfg[0]) | (U64(cfg[1]) << 32);
    U64 rng = splitmix64(seed ^ (U64(cfg[2]) * 0xd6e8feb86659fd93ULL) ^
                         (U64(row) * 0x9e3779b97f4a7c15ULL));
    double u = double(rng >> 11) * (1.0 / 9007199254740992.0);
    cdf = 0;
    int chosen = k - 1;
    for (int i = 0; i < k; ++i) {
      cdf += probs[i] * inv;
      if (cdf > u) {
        chosen = i;
        break;
      }
    }
    ids[row] = int(~unsigned(cand[chosen]));
  }
}
} // namespace

extern "C" int sample_logits_fp16(const half *logits, int rows, int vocab,
                                  const int *recent, int recent_len,
                                  const unsigned *cfg, int *out_ids,
                                  int *out_flags, Stream s) {
  if (rows < 1 || rows > 16 || vocab != 202048 || recent_len < 0 ||
      recent_len > 128)
    return cudaErrorInvalidValue;
  sample_rows_fp16<<<rows, 512, 0, s>>>(logits, vocab, recent, recent_len, cfg,
                                       out_ids, out_flags);
  return cudaGetLastError();
}

// SM86 INT8 prefill. One 256-thread CTA owns a token for both quantizers.
static __device__ __forceinline__ float warp_amax(float x) {
#pragma unroll
  for (int d = 16; d; d >>= 1)
    x = fmaxf(x, __shfl_xor_sync(0xffffffff, x, d));
  return x;
}

static __device__ __forceinline__ float row_inverse(float amax, float *scale) {
  __shared__ float maxima[8];
  int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
  amax = warp_amax(amax);
  if (!lane)
    maxima[warp] = amax;
  __syncthreads();
  amax = warp_amax(lane < 8 ? maxima[lane] : 1.e-8f);
  if (!threadIdx.x)
    scale[blockIdx.x] = amax / 127.f;
  return 127.f / amax;
}

static __device__ __forceinline__ int8_t quant_byte(float x, float inv) {
  return max(-127, min(127, __float2int_rn(x * inv)));
}

__global__ void quant_rows(const uint4 *x, uint2 *out, float *scale, int width) {
  int base = blockIdx.x * width;
  float amax = 0.f;
  for (int j = threadIdx.x; j < width; j += 256) {
    uint4 v = x[base + j];
    half h[8];
    memcpy(h, &v, sizeof(v));
#pragma unroll
    for (int t = 0; t < 8; t++)
      amax = fmaxf(amax, fabsf(__half2float(h[t])));
  }
  float inv = row_inverse(amax, scale);
  for (int j = threadIdx.x; j < width; j += 256) {
    uint4 v = x[base + j];
    half h[8];
    memcpy(h, &v, sizeof(v));
    int8_t bytes[8];
#pragma unroll
    for (int t = 0; t < 8; t++)
      bytes[t] = quant_byte(__half2float(h[t]), inv);
    uint2 packed;
    memcpy(&packed, bytes, sizeof(packed));
    out[base + j] = packed;
  }
}

extern "C" int quant_fp16_to_i8(const half *x, int8_t *out, float *row_scale,
                                int m, int k, Stream s) {
  if (m <= 0 || k <= 0 || k % 256)
    return cudaErrorInvalidValue;
  quant_rows<<<m, 256, 0, s>>>((const uint4 *)x, (uint2 *)out, row_scale, k / 8);
  return cudaGetLastError();
}

static __device__ __forceinline__ float4 rescale(int4 v, float xs, float4 ws) {
  return make_float4(v.x * xs * ws.x, v.y * xs * ws.y, v.z * xs * ws.z,
                     v.w * xs * ws.w);
}

__global__ void dequant_rows(const int4 *y, const float *xs, const float4 *ws,
                             uint2 *out, int width) {
  int j = blockIdx.x * 256 + threadIdx.x;
  if (j >= width)
    return;
  int i = blockIdx.y * width + j;
  float4 f = rescale(y[i], xs[blockIdx.y], ws[j]);
  out[i] = make_uint2(word(__floats2half2_rn(f.x, f.y)),
                      word(__floats2half2_rn(f.z, f.w)));
}

extern "C" int dequant_i32_to_fp16(const int32_t *y32, const float *x_scale,
                                   const float *w_scale, half *out, int m,
                                   int n, Stream s) {
  if (m <= 0 || n <= 0 || n % 8)
    return cudaErrorInvalidValue;
  dequant_rows<<<dim3((n + 1023) / 1024, m), 256, 0, s>>>(
      (const int4 *)y32, x_scale, (const float4 *)w_scale, (uint2 *)out, n / 4);
  return cudaGetLastError();
}

static __device__ __forceinline__ void swiglu4(const int4 *gu, float xs,
                                               const float4 *ws, int width,
                                               float (&v)[4]) {
  float4 g = rescale(gu[0], xs, ws[0]);
  float4 u = rescale(gu[width], xs, ws[width]);
  v[0] = __fdividef(g.x, 1.f + __expf(-g.x)) * u.x;
  v[1] = __fdividef(g.y, 1.f + __expf(-g.y)) * u.y;
  v[2] = __fdividef(g.z, 1.f + __expf(-g.z)) * u.z;
  v[3] = __fdividef(g.w, 1.f + __expf(-g.w)) * u.w;
}

__global__ void swiglu_rows(const int4 *gu, const float *xs, const float4 *ws,
                            U *out, float *scale, int width) {
  int base = blockIdx.x * width;
  gu += 2 * base;
  float x = xs[blockIdx.x], amax = 0.f;
  for (int j = threadIdx.x; j < width; j += 256) {
    float v[4];
    swiglu4(gu + j, x, ws + j, width, v);
#pragma unroll
    for (int t = 0; t < 4; t++)
      amax = fmaxf(amax, fabsf(v[t]));
  }
  float inv = row_inverse(amax, scale);
  for (int j = threadIdx.x; j < width; j += 256) {
    float v[4];
    swiglu4(gu + j, x, ws + j, width, v);
    int8_t bytes[4];
#pragma unroll
    for (int t = 0; t < 4; t++)
      bytes[t] = quant_byte(v[t], inv);
    U packed;
    memcpy(&packed, bytes, sizeof(packed));
    out[base + j] = packed;
  }
}

extern "C" int swiglu_i32_to_i8(const int32_t *gu32, const float *x_scale,
                               const float *w_scale, int8_t *out_i8,
                               float *out_scale, int m, int hidden, Stream s) {
  if (m <= 0 || hidden <= 0 || hidden % 256)
    return cudaErrorInvalidValue;
  swiglu_rows<<<m, 256, 0, s>>>((const int4 *)gu32, x_scale,
                                (const float4 *)w_scale, (U *)out_i8,
                                out_scale, hidden / 4);
  return cudaGetLastError();
}
