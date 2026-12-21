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
                       const int *pos, const float2 *trig, bool local) {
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
  int off = p * 256 + (h - 32) * 128;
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
                  const float2 *rot, int n, int local, Stream s) {
  rotate<<<34 * n, 64, 0, s>>>(x, q, k, v, p, rot, local);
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
