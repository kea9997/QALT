/* Adapted from Glimmer Turbo u4-kernels.cuh for QALT fractional INT4.
MIT License

Copyright (c) 2026 The glimmer-turbo authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

// 256 values of 8 columns as P nibble planes
template <int P> struct u4_act {
  int4 q[P][2][32]; // B fragments: plane, values 0-127 or 128-255, lane
  float4 s[4]; // lane % 4, for the columns 2t and 2t + 1: both scales, both
               // sums of the values
};

// v[0..3] are the values 64j + 16word + 4t + {0..3} and v[4..7] the 4 values 32
// further. The column becomes v*scale.
static __device__ __forceinline__ int u4_offset(const int lane) {
  return (lane / 8) * 64 + ((lane / 4) % 2) * 16 + (lane % 4) * 4;
}

template <int P>
static __device__ __forceinline__ void
u4_quant(const float (&v)[8], const float scale, u4_act<P> &y, const int n) {
  const int lane = threadIdx.x, j = lane / 8, word = (lane / 4) % 2,
            t = lane % 4;
  float amax = 0.0f;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    amax = fmaxf(amax, fabsf(v[i]));
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFF, amax, o));
  }
  constexpr float qmax = (1 << (4 * P - 1)) - 1;
  const float s = amax / qmax, is = amax > 0.0f ? qmax / amax : 0.0f;
  int q[8], sum = 0;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    q[i] = (int)rintf(v[i] * is);
    sum += q[i];
  }
#pragma unroll
  for (int o = 16; o > 0; o >>= 1) {
    sum += __shfl_xor_sync(0xFFFFFFFF, sum, o);
  }
  // byte i of word p: plane p of q[i] (low) and q[i + 4] (high)
  uint32_t even[4], odd[4];
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const uint32_t lo = q[i], hi = q[i + 4];
    even[i] = (lo & 0x0F0F) | ((hi & 0x0F0F) << 4); // planes 0 and 2
    odd[i] = ((lo >> 4) & 0x0F0F) | (hi & 0xF0F0);  // planes 1 and 3
  }
#pragma unroll
  for (int p = 0; p < P; p++) {
    const uint32_t *w = p % 2 ? odd : even;
    ((uint32_t *)&y.q[p][j / 2][n * 4 + t])[2 * (j % 2) + word] = __byte_perm(
        w[0] | w[1] << 16, w[2] | w[3] << 16, p / 2 ? 0x7531 : 0x6420);
  }
  if (lane == 0) {
    float *s01 = (float *)&y.s[n / 2] + n % 2;
    s01[0] = scale * s;
    s01[2] = scale * s * (float)sum;
  }
}

template <bool streaming>
static __device__ __forceinline__ int4
u4_load(const int4 *p) { // bypasses L1: the weights are read once
  int4 v;
  if constexpr (streaming) {
    asm("ld.global.cs.v4.b32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(p));
  } else {
    asm volatile("ld.global.cg.v4.b32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
  }
  return v;
}

// c += a*b, only the plane with the sign bits is signed
template <bool b_signed>
static __device__ __forceinline__ void u4_mma(int (&c)[4], const int4 &a,
                                              const int b0, const int b1) {
  if constexpr (b_signed) {
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  } else {
    asm("mma.sync.aligned.m16n8k64.row.col.s32.s4.u4.s32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
  }
}

// QALT-native layout: two adjacent 32-wide nibbles per byte, signed by XOR.
__device__ int addr(int row, int index) {
  int i = index % 32;
  return 512 * (index / 64) + 64 * (row % 8) + 16 * ((i / 4) % 4) +
         8 * (i / 16) + 4 * (row / 8) + i % 4;
}
__global__ void transform(const unsigned char *src, unsigned char *packed,
                          int groups) {
  int row = threadIdx.x / 16;
  int base = (blockIdx.x / groups) * 16 + row, u = blockIdx.x % groups;
  int off = 128 * (base * groups + u);
  int i = threadIdx.x % 16;

#pragma unroll
  for (int j = 0; j < 4; j++) {
    int at = off + j * 32 + i;
    int t = blockIdx.x * 2048 + addr(row, j * 64 + 2 * i);
    {
      unsigned a = src[at], b = src[at + 16];
      packed[t] = ((a & 15) | (b << 4)) ^ 0x88;
      packed[t + 1] = ((a >> 4) | (b & 240)) ^ 0x88;
    }
  }
}
// One warp per row. Each group's extreme weights occur at q = 0 and q = 15.
__global__ void row_scales_from_meta(const half2 *meta, float *scales, int n,
                                     int groups) {
  int r = blockIdx.x * 8 + threadIdx.x / 32, lane = threadIdx.x % 32;
  if (r >= n)
    return;
  float amax = 1.e-8f;
  for (int g = lane; g < groups; g += 32) {
    float2 dm = __half22float2(meta[r * groups + g]);
    amax = fmaxf(amax, fmaxf(fabsf(dm.x), fabsf(15.f + dm.x)) * fabsf(dm.y));
  }
#pragma unroll
  for (int d = 16; d; d >>= 1)
    amax = fmaxf(amax, __shfl_down_sync(0xffffffff, amax, d));
  if (!lane)
    scales[r] = amax / 127.f;
}

// Undo the signed nibble layout once for both prefill formats. Each store
// covers eight consecutive weights (uint4 for half, uint2 for int8).
template <typename Vec>
__global__ void unpack_planes(const unsigned *src, const half2 *meta, Vec *out,
                              int groups, const float *scales) {
  int row = threadIdx.x / 16, lane = threadIdx.x % 16;
  int r = blockIdx.y * 16 + row, u = r * groups + blockIdx.x;
  int tile = blockIdx.y * groups + blockIdx.x;
  float inv = 0.f;
  if constexpr (sizeof(Vec) == 8)
    inv = 1.f / scales[r];
  half2 dm = meta[u], z = __half2half2(dm.x), s = __half2half2(dm.y);
  int first = (lane / 4) * 64 + 8 * (lane % 4);
  unsigned p = src[tile * 512 + addr(row, first) / 4] ^ 0x88888888;
  unsigned q = src[tile * 512 + addr(row, first + 4) / 4] ^ 0x88888888;
#pragma unroll
  for (int j = 0; j < 2; j++) {
    half2 a[4];
#pragma unroll
    for (int t = 0; t < 4; t++) {
      unsigned v = (t < 2 ? p : q) >> ((t % 2) * 16 + 4 * j);
      unsigned x = (v & 15) | ((v & 0xf00) << 8) | 0x64006400u;
      half2 h = __halves2half2(__ushort_as_half(x & 65535),
                               __ushort_as_half(x >> 16));
      a[t] = __hmul2(__hadd2(__hsub2(h, __float2half2_rn(1024.f)), z), s);
    }
    Vec vec;
    if constexpr (sizeof(Vec) == 8) {
      int8_t bytes[8];
#pragma unroll
      for (int t = 0; t < 4; t++) {
        float2 v = __half22float2(a[t]);
        bytes[2 * t] = max(-127, min(127, __float2int_rn(v.x * inv)));
        bytes[2 * t + 1] = max(-127, min(127, __float2int_rn(v.y * inv)));
      }
      memcpy(&vec, bytes, 8);
    } else {
      memcpy(&vec, a, 16);
    }
    out[32 * u + first / 8 + 4 * j] = vec;
  }
}

extern "C" int plane_layout(const unsigned char *w, const half2 *m, void *dst,
                            int n, int k, int pack, cudaStream_t stream) {
  if (n % 16 || k % 256)
    return cudaErrorInvalidValue;
  int tiles = n / 16 * (k / 256);
  if (pack)
    transform<<<tiles, 256, 0, stream>>>(w, (unsigned char *)dst, k / 256);
  else
    unpack_planes<<<dim3(k / 256, n / 16), 256, 0, stream>>>(
        (const unsigned *)w, m, (uint4 *)dst, k / 256, nullptr);
  return cudaGetLastError();
}

extern "C" int plane_to_i8(const unsigned *w, const half2 *meta, int8_t *out,
                           float *row_scale, int n, int k, cudaStream_t s) {
  if (n <= 0 || k <= 0 || n % 16 || k % 256)
    return cudaErrorInvalidValue;
  row_scales_from_meta<<<(n + 7) / 8, 256, 0, s>>>(meta, row_scale, n, k / 256);
  unpack_planes<<<dim3(k / 256, n / 16), 256, 0, s>>>(
      w, meta, (uint2 *)out, k / 256, row_scale);
  return cudaGetLastError();
}
template <int P, bool skip_first = false, bool partial = false>
__global__ void planes(const half *x, u4_act<P> *tiles, int nu, int ncol,
                       const half *extra = nullptr, int count = 0) {
  int lane = threadIdx.x, c = 8 * blockIdx.y + threadIdx.y, u = blockIdx.x;
  if constexpr (partial) {
    if (u % 4 == 0 && u / 4 < count)
      return;
  }
  if constexpr (skip_first) {
    if (u % 4 == 0)
      return;
  }
  float v[8] = {};
  if (c < ncol) {
    const half *row = x + (c * nu + u) * 256 + u4_offset(lane);
    if constexpr (skip_first) {
      int dense = u - u / 4 - 1;
      if (dense < count)
        row = extra + (c * count + dense) * 256 + u4_offset(lane);
    }
#pragma unroll
    for (int j = 0; j < 4; j++) {
      v[j] = row[j];
      v[j + 4] = row[j + 32];
    }
  }
  u4_quant<P>(v, 1.f, tiles[u * 2 + blockIdx.y], threadIdx.y);
}

template <int P, int nt, int nw, bool swiglu, int shard = 0, int limbs = 1,
          bool streaming = false>
__global__ void __launch_bounds__(nw * 32)
    plane_mm(const int4 *weights, const half2 *meta, const u4_act<P> *act,
             half *dst, int nu, int tiles, int ncol, int extra = 0,
             const float *seed = nullptr) {
  constexpr int ncg = 2;
  constexpr bool clamp = false;
  extern __shared__ float shmem[];
  constexpr int nr = swiglu ? nt / 2 : nt, ns = nt * ncg * 4;
  int lane = threadIdx.x, g = lane / 4, t = lane % 4, iw = threadIdx.y, iv = 0;
  int tile0 = blockIdx.x * nr;
  if constexpr (shard == -3) {
    // Skip the prefix of warp-zero groups owned by the other rank.
    tile0 += 16 * min(extra, 1 + tile0 / 48);
  }
  if constexpr (shard == 1) {
    tile0 += extra * 16;
    // Skip every fourth 256-wide group (warp zero of the down projection).
    tile0 += 16 * (1 + tile0 / 48);
  }
  const int4 *xq[nt];
  const half2 *xd[nt];
#pragma unroll
  for (int i = 0; i < nt; i++) {
    int tile = min(tile0 + i % nr, tiles - 1) +
               (i / nr) * (shard == -2 ? 1248 : tiles);
    xq[i] = weights + tile * nu * 128 + lane;
    xd[i] = meta + tile * nu * 16 + g;
  }
  float sum[nt][ncg][4];
  float *fsum = &sum[0][0][0];
#pragma unroll
  for (int i = 0; i < ns; i++) {
    fsum[i] = 0.0f;
  }

  int start = iw + (shard == 2);
  if constexpr (shard == -4) {
    // Continue warp zero *from* the peer's exact FP32 accumulator.
    // Adding two independently rounded partial sums would change logits.
    if (iw == 0) {
      start = 4 * extra;
#pragma unroll
      for (int k = 0; k < nt; k++)
        for (int c = 0; c < 2; c++)
          for (int i = 0; i < 4; i++) {
            int col = 8 * c + 2 * t + i % 2;
            sum[k][c][i] =
                seed[(col * tiles + tile0 + k) * 16 + g + 8 * (i / 2)];
          }
    }
  }
  for (int iu = start; iu < nu; iu += (shard == 2 ? 4 : nw)) {
    const int u = iu;
    int4 x[nt][4];
#pragma unroll
    for (int k = 0; k < nt; k++) {
#pragma unroll
      for (int j = 0; j < 4; j++) {
        x[k][j] = u4_load<streaming>(
            xq[k] + (int64_t)(clamp ? min(u, nu - 1) : u) * 128 + j * 32);
      }
    }

    // Signed nibbles are original values minus eight; retain both FP16 metadata
    // fields.
    float d[nt][2], m[nt][2];
#pragma unroll
    for (int k = 0; k < nt; k++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const half2 dm = *(const half2 *)(xd[k] + u * 16 + 8 * r);
        d[k][r] = __high2float(dm);
        m[k][r] = (8.f + __low2float(dm)) * d[k][r];
      }
    }

#pragma unroll
    for (int c = 0; c < ncg; c++) {
      const u4_act<P> &y = act[(int64_t)u * ncg + c];
      int4 b[P][2];
#pragma unroll
      for (int p = 0; p < P; p++) {
        b[p][0] = y.q[p][0][lane];
        b[p][1] = y.q[p][1][lane];
      }
      const float4 s = y.s[t];

#pragma unroll
      for (int k = 0; k < nt; k++) {
        int q[4] = {};
        if constexpr (P == 4 && limbs > 1) {
          // Independent signed high and unsigned low limbs. Recombine
          // in integer arithmetic before applying either FP32 scale.
          int acc[limbs][4] = {};
#pragma unroll
          for (int p = 3; p >= 0; --p) {
            const int limb = p / (4 / limbs);
            if (limbs == 2 && (p & 1) == 0) {
#pragma unroll
              for (int j = 0; j < 4; ++j)
                acc[limb][j] *= 16;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
              const int4 &bj = b[p][j / 2];
              if (p == 3)
                u4_mma<true>(acc[limb], x[k][j], j % 2 ? bj.z : bj.x,
                             j % 2 ? bj.w : bj.y);
              else
                u4_mma<false>(acc[limb], x[k][j], j % 2 ? bj.z : bj.x,
                              j % 2 ? bj.w : bj.y);
            }
          }
#pragma unroll
          for (int i = 0; i < 4; ++i)
            if constexpr (limbs == 2)
              q[i] = acc[1][i] * 256 + acc[0][i];
            else
              q[i] = (acc[3][i] * 4096 + acc[2][i] * 256) +
                     (acc[1][i] * 16 + acc[0][i]);
        } else {
#pragma unroll
          for (int p = P - 1; p >= 0; p--) {
#pragma unroll
            for (int i = 0; i < 4; i++) {
              q[i] <<= 4;
            }
#pragma unroll
            for (int j = 0; j < 4; j++) {
              const int4 &bj = b[p][j / 2];
              if (p == P - 1) {
                u4_mma<true>(q, x[k][j], j % 2 ? bj.z : bj.x,
                             j % 2 ? bj.w : bj.y);
              } else {
                u4_mma<false>(q, x[k][j], j % 2 ? bj.z : bj.x,
                              j % 2 ? bj.w : bj.y);
              }
            }
          }
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          float &f = sum[k][c][i];
          f += d[k][i / 2] * ((i % 2 ? s.y : s.x) * (float)q[i]) +
               m[k][i / 2] * (i % 2 ? s.w : s.z);
        }
      }
    }
  }

  if constexpr (shard >= 2) {
#pragma unroll
    for (int k = 0; k < nr; k++)
      for (int c = 0; c < 2; c++)
        for (int i = 0; i < 4; i++) {
          int col = 8 * c + 2 * t + i % 2;
          if (tile0 + k < tiles)
            ((float *)dst)[(iw * 16 + col) * tiles * 16 + (tile0 + k) * 16 + g +
                           8 * (i / 2)] = sum[k][c][i];
        }
    return;
  }
  if (iw > 0) {
#pragma unroll
    for (int i = 0; i < ns; i++) {
      shmem[((iv * (nw - 1) + iw - 1) * ns + i) * 32 + lane] = fsum[i];
    }
  }
  if (nw > 1) {
    __syncthreads();
  }
  if (iw > 0) {
    return;
  }
#pragma unroll
  for (int i = 0; i < ns * (nw - 1); i++) {
    fsum[i % ns] += shmem[(iv * (nw - 1) * ns + i) * 32 + lane];
  }

#pragma unroll
  for (int k = 0; k < nr; k++)
    for (int c = 0; c < 2; c++)
      for (int i = 0; i < 4; i++) {
        int col = 8 * c + 2 * t + i % 2;
        if (col < ncol && tile0 + k < tiles) {
          float v = sum[k][c][i];
          if constexpr (swiglu)
            v = v * sum[nr + k][c][i] / (1.f + __expf(-v));
          int tile = tile0 + k;
          int at = col * tiles + tile;
          if constexpr (shard == -1) {
            // The helper returns only the extra activated columns, packed
            // after the 20 groups it reduces on its own device.
            at = tile < 320 ? col * 320 + tile
                            : 16 * 320 + col * (tiles - 320) + (tile - 320);
          }
          dst[at * 16 + g + 8 * (i / 2)] = __float2half(v);
        }
      }
}
template <int P, int nt, int nw, bool gate, int limbs = 1,
          bool streaming = false>
void launch_mm(const int4 *w, const half2 *mt, const half *x, half *out,
               void *scratch, int n, int k, int a, cudaStream_t stream) {
  const int nu = k / 256, tiles = n / (gate ? 32 : 16), nr = gate ? nt / 2 : nt;
  auto act = static_cast<u4_act<P> *>(scratch);
  static_assert(sizeof(u4_act<P>) <= 4224);
  planes<<<dim3(nu, 2), dim3(32, 8), 0, stream>>>(x, act, nu, a);
  plane_mm<P, nt, nw, gate, 0, limbs, streaming>
      <<<(tiles + nr - 1) / nr, dim3(32, nw),
         nt * 8 * 32 * (nw - 1) * sizeof(float), stream>>>(w, mt, act, out, nu,
                                                           tiles, a);
}
extern "C" int plane4(const int4 *w, const half2 *mt, const half *x, half *out,
                      void *scratch, int n, int k, int a, int gate, int bits,
                      cudaStream_t stream) {
  if (a < 1 || a > 16 || n % (gate ? 32 : 16) || k % 256)
    return cudaErrorInvalidValue;
#define OP(P, N, W, G)                                                         \
  launch_mm<P, N, W, G>(w, mt, x, out, scratch, n, k, a, stream)
  if (gate) {
    if (bits == 12)
      OP(3, 4, 2, true);
    else
      launch_mm<4, 4, 2, true, 4, false>(w, mt, x, out, scratch, n, k, a,
                                         stream);
  } else if (bits == 12)
    OP(3, 2, 3, false);
  else if (n == 6656 && k == 19968)
    launch_mm<4, 2, 4, false, 2, true>(w, mt, x, out, scratch, n, k, a, stream);
  else if (n == 8704 || n == 6656)
    launch_mm<4, 2, 4, false, 4, true>(w, mt, x, out, scratch, n, k, a, stream);
  else
    OP(4, 4, 4, false);
  return cudaGetLastError();
}

// sharded FFN verification. Reconstruct the original warp sum in exactly
// the same order, including the original final conversion to half.
__global__ void restore_sum(const float *first, const float *others,
                            half *dst) {
  constexpr int n = 16 * 6656;
  int i = blockIdx.x * 256 + threadIdx.x;
  dst[i] = __float2half_rn(((first[i] + others[i]) + others[n + i]) +
                           others[2 * n + i]);
}
extern "C" int combine(const float *first, const float *others, half *dst,
                       cudaStream_t stream) {
  restore_sum<<<416, 256, 0, stream>>>(first, others, dst);
  return cudaGetLastError();
}
extern "C" int matrix_partition(int code, const int4 *w, const half2 *mt,
                                const half *x, half *out, void *scratch,
                                const half *extra, int count,
                                cudaStream_t stream) {
  if (count < 0 || count > 16 || (code == 2 && count && !extra))
    return cudaErrorInvalidValue;
  auto act = static_cast<u4_act<4> *>(scratch);
  if (code == 1) {
    planes<<<dim3(26, 2), dim3(32, 8), 0, stream>>>(x, act, 26, 16);
    plane_mm<4, 4, 2, true, 1, 1, true>
        <<<464 - count * 8, dim3(32, 2), 4096, stream>>>(w, mt, act, out, 26,
                                                         1248, 16, count);
  } else if (code == 2) {
    planes<4, true>
        <<<dim3(78, 2), dim3(32, 8), 0, stream>>>(x, act, 78, 16, extra, count);
    plane_mm<4, 2, 3, false, 2, 4, true>
        <<<208, dim3(32, 3), 0, stream>>>(w, mt, act, out, 78, 416, 16);
  } else if (code == 3) {
    planes<<<dim3(20, 2), dim3(32, 8), 0, stream>>>(x, act, 20, 16);
    plane_mm<4, 1, 1, false, 3>
        <<<416, dim3(32, 1), 0, stream>>>(w, mt, act, out, 20, 416, 16);
  } else if (code == 4) {
    planes<<<dim3(26, 2), dim3(32, 8), 0, stream>>>(x, act, 26, 16);
    plane_mm<4, 4, 2, true, -1><<<160 + 8 * count, dim3(32, 2), 4096, stream>>>(
        w, mt, act, out, 26, 320 + 16 * count, 16);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}

// Gate the 32 attention heads and immediately pack the same rounded FP16
// values. One warp owns a 256-element group. No intermediate global store.
__global__ void attention_tiles(const half *gate, const half *value,
                                u4_act<4> *tiles) {
  int c = blockIdx.y * 8 + threadIdx.y, u = blockIdx.x;
  int base = u * 256 + u4_offset(threadIdx.x);
  float v[8];
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    int i = base + (j & 3) + 32 * (j >> 2);
    float x = __half2float(gate[c * 8704 + 4608 + i]);
    float b = __half2float(value[c * 4096 + i]);
    v[j] = __half2float(__float2half_rn(b / (1.f + __expf(-x))));
  }
  u4_quant<4>(v, 1.f, tiles[2 * u + blockIdx.y], threadIdx.y);
}
extern "C" int attention_out(const int4 *w, const half2 *mt, const half *g,
                             const half *x, half *out, void *scratch,
                             cudaStream_t stream) {
  auto act = static_cast<u4_act<4> *>(scratch);
  attention_tiles<<<dim3(16, 2), dim3(32, 8), 0, stream>>>(g, x, act);
  plane_mm<4, 2, 4, false, 0, 4, true>
      <<<208, dim3(32, 4), 6144, stream>>>(w, mt, act, out, 16, 416, 16);
  return cudaGetLastError();
}

// Local leading columns of the fused gate/up projection. "tiles" is
// the output stride. The two inputs still start 1,248 tiles apart.
extern "C" int tp_gate_prefix(const int4 *w, const half2 *mt, const half *x,
                              half *out, void *scratch, int groups,
                              cudaStream_t stream) {
  if (groups < 1 || groups >= 78)
    return cudaErrorInvalidValue;
  auto act = static_cast<u4_act<4> *>(scratch);
  planes<<<dim3(26, 2), dim3(32, 8), 0, stream>>>(x, act, 26, 16);
  plane_mm<4, 4, 2, true, -2><<<groups * 8, dim3(32, 2), 4096, stream>>>(
      w, mt, act, out, 26, groups * 16, 16);
  return cudaGetLastError();
}

// Two ranks share a prefix of the first K lane. The original local and
// remote strides differ, so keep these launches separate from the fixed split.
extern "C" int tp_partial(int code, const int4 *w, const half2 *mt,
                          const half *x, half *out, void *scratch,
                          const float *seed, int m, cudaStream_t stream) {
  if (m < 1 || m >= 20)
    return cudaErrorInvalidValue;
  auto act = static_cast<u4_act<4> *>(scratch);
  if (code == 1 || code == 4) {
    planes<<<dim3(26, 2), dim3(32, 8), 0, stream>>>(x, act, 26, 16);
    if (code == 1)
      plane_mm<4, 4, 2, true, -3><<<(78 - m) * 8, dim3(32, 2), 4096, stream>>>(
          w, mt, act, out, 26, 1248, 16, m);
    else
      plane_mm<4, 4, 2, true><<<m * 8, dim3(32, 2), 4096, stream>>>(
          w, mt, act, out, 26, m * 16, 16);
  } else if (code == 2 && seed) {
    planes<4, false, true>
        <<<dim3(78, 2), dim3(32, 8), 0, stream>>>(x, act, 78, 16, nullptr, m);
    plane_mm<4, 2, 4, false, -4><<<208, dim3(32, 4), 6144, stream>>>(
        w, mt, act, out, 78, 416, 16, m, seed);
  } else if (code == 3) {
    planes<<<dim3(m, 2), dim3(32, 8), 0, stream>>>(x, act, m, 16);
    plane_mm<4, 1, 1, false, 3>
        <<<416, dim3(32, 1), 0, stream>>>(w, mt, act, out, m, 416, 16);
  } else
    return cudaErrorInvalidValue;
  return cudaGetLastError();
}
