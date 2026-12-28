// SM120 NVRTC kernels, no toolkit headers or host compiler required.
// Packed E2M1 always stores the even element in the low nibble.
using u8 = unsigned char;
using u16 = unsigned short;
using u64 = unsigned long long;

__device__ inline float bf(u16 x) { return __uint_as_float(unsigned(x) << 16); }
__device__ inline u16 rb(float x) {
    u16 y;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(y) : "f"(x));
    return y;
}
__device__ inline float e4(u8 x) {
    // Nonnegative E4M3 block scales including subnormals.
    return x < 8 ? x * (1.f / 512) : __uint_as_float((unsigned(x) + 960u) << 20);
}
__device__ inline float e2(unsigned x) {
    unsigned a = x & 7;
    unsigned b = a > 1 ? (a + 252) << 22 : a * (252u << 22);
    return __uint_as_float(b | ((x & 8) << 28));
}
__device__ inline u8 fp8(float x) {
    u16 y;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(y) : "f"(0.f), "f"(x));
    return u8(y);
}
__device__ inline u8 fp4(float a, float b) {
    unsigned y;
    asm("{ .reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %1, %2; "
        "mov.b32 %0, {t, 0, 0, 0}; }" : "=r"(y) : "f"(b), "f"(a));
    return u8(y);
}

// One thread per 16 values, using cuBLASLt's 128-row scale layout for GEMM.
// With linear scales this also encodes global K/V (unit global scale).
extern "C" __global__ void encode4(const u16* x, u8* out, u8* scale,
                                  const float* global, int rows, int groups,
                                  int padded, int swizzle) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= padded * groups) return;
    int r = i / groups, g = i % groups;
    int j = swizzle ? (r/128*groups/4 + g/4)*512 + (r%32)*16 + (r%128)/32*4 + g%4 : i;
    if (r >= rows) { scale[j] = 0; return; }
    float v[16], m = 0.f;
    #pragma unroll
    for (int k = 0; k < 16; k++) {
        v[k] = bf(x[i*16+k]);
        m = fmaxf(m, fabsf(v[k]));
    }
    u8 s = fp8(fmaxf(m / (6.f * *global), 1.f / 512));
    scale[j] = s;
    float d = e4(s) * *global;
    u64 packed = 0;
    #pragma unroll
    for (int k = 0; k < 8; k++)
        packed |= u64(fp4(v[k*2]/d, v[k*2+1]/d)) << (8*k);
    ((u64*)out)[i] = packed;
}

extern "C" __global__ void unpack4(const u64* w, const u8* scale, const float* mult,
                                  u16* out, int groups, int perrow) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= groups) return;
    float s = e4(scale[i]) * mult[i / perrow];
    u64 data = w[i];
    #pragma unroll
    for (int k = 0; k < 16; k++) out[i*16+k] = rb(e2(data >> (4*k)) * s);
}

// Warp-per-row W4A16 decode, without a temporary expanded weight matrix.
extern "C" __global__ void gemv4(const u64* w, const u8* scales,
                                const float* mult, const u16* x, u16* out,
                                int n, int groups) {
    int lane = threadIdx.x % 32;
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (row >= n) return;
    float sum = 0;
    for (int g = lane; g < groups; g += 32) {
        int idx = row * groups + g;
        float s = e4(scales[idx]) * mult[row];
        u64 data = w[idx];
        float t = 0;
        #pragma unroll
        for (int k = 0; k < 16; k++)
            t += bf(rb(e2(data >> (4*k)) * s)) * bf(x[16*g+k]);
        sum += t;
    }
    for (int i = 16; i; i /= 2) sum += __shfl_down_sync(0xffffffff, sum, i);
    if (!lane) out[row] = rb(sum);
}

// One warp multiplies 16 output channels by 8 token rows. Each 64-wide
// K slice carries four independent FP8 scales per operand row on SM120.
extern "C" __global__ void mma4(const unsigned* w, const unsigned* ws,
                                const unsigned* x, const unsigned* xs,
                                const float* alpha, u16* out, int rows,
                                int n, int k) {
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int row = warp * 16, col = blockIdx.y * 8;
    if (row >= n) return;
    int g = threadIdx.x / 4 % 8, t = threadIdx.x % 4;
    int ar = row + g, br = min(col + g, rows - 1);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    #pragma unroll 4
    for (int i = 0; i < k / 64; i++) {
        const unsigned* a = w + ar * (k/8) + 8*i + t;
        const unsigned* b = x + br * (k/8) + 8*i + t;
        unsigned sa = ws[(ar + 8*(t&1)) * (k/64) + i];
        unsigned sb = xs[br * (k/64) + i];
        asm volatile(
            "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(a[0]), "r"(a[k]), "r"(a[4]), "r"(a[k+4]),
              "r"(b[0]), "r"(b[4]), "r"(sa), "r"(sb));
    }
    int r = col + 2*t;
    if (r < rows) {
        out[r*n + ar] = rb(c0 * alpha[ar]);
        out[r*n + ar+8] = rb(c2 * alpha[ar+8]);
    }
    if (r+1 < rows) {
        out[(r+1)*n + ar] = rb(c1 * alpha[ar]);
        out[(r+1)*n + ar+8] = rb(c3 * alpha[ar+8]);
    }
}

// W4A16: dequantize fragments in registers and preserve BF16 activations.
__device__ inline unsigned pair(u8 v, float s) {
    return unsigned(rb(e2(v)*s)) | (unsigned(rb(e2(v>>4)*s)) << 16);
}
extern "C" __global__ void mma16(const u8* w, const u8* ws, const float* scale,
                                 const unsigned* x, u16* out, int rows, int n, int k) {
    int base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 16;
    if (base >= n) return;
    int g = threadIdx.x / 4 % 8, t = threadIdx.x % 4;
    int a = base + g, b = min(int(blockIdx.y)*8 + g, rows-1);
    float c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    #pragma unroll 4
    for (int i = 0; i < k/16; i++) {
        const u8* p = w + (a*k/2 + 8*i + t);
        const unsigned* q = x + (b*k/2 + 8*i + t);
        float s0 = e4(ws[a*(k/16)+i])*scale[a];
        float s1 = e4(ws[(a+8)*(k/16)+i])*scale[a+8];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(pair(p[0],s0)), "r"(pair(p[4*k],s1)), "r"(pair(p[4],s0)),
              "r"(pair(p[4*k+4],s1)), "r"(q[0]), "r"(q[4]));
    }
    int r = blockIdx.y*8 + 2*t;
    if (r < rows) {
        out[r*n + a] = rb(c0);
        out[r*n + a+8] = rb(c2);
    }
    if (r+1 < rows) {
        out[(r+1)*n + a] = rb(c1);
        out[(r+1)*n + a+8] = rb(c3);
    }
}

__device__ inline float sum32(float x) {
    #pragma unroll
    for (int j = 16; j; j >>= 1) x += __shfl_xor_sync(0xffffffff, x, j);
    return x;
}
__device__ inline float inv(float ss, float eps) {
    __shared__ float partial[8];
    float z = sum32(ss);
    __syncthreads();
    if (!(threadIdx.x % 32)) partial[threadIdx.x/32] = z;
    __syncthreads();
    return rsqrtf(sum32(threadIdx.x % 32 < 8 ? partial[threadIdx.x % 32] : 0.f)/6656.f + eps);
}

// The original QALT target uses a normalized embedding and FP32 residuals.
extern "C" __global__ void embed(const u64* w, const u8* s, const float* global,
                                 const int* ids, float* residual, u16* x, const float* pre) {
    int id = ids[blockIdx.x], t = threadIdx.x;
    float v[26], ss = 0;
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        int i = t + j*256, b = id*416 + i/16;
        float a = e2(w[b] >> (4*(i%16))) * (e4(s[b]) * *global);
        v[j] = a;
        ss += a*a;
    }
    float z = pre ? inv(ss, 1.e-5f) : 1.f;
    float u = 1.f;
    if (pre) u = inv(ss*z*z, 1.e-5f);
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        int i = t+j*256, p = blockIdx.x*6656+i;
        residual[p] = v[j]*z;
        if (pre) x[p] = rb(v[j]*z*u*pre[i]);
    }
}

// Match the former standalone BF16 gain pass before RMS, RoPE and gating.
__device__ __forceinline__ float scaled(u16 v, const float* gains, int row) {
    return gains ? bf(rb(bf(v)*gains[row])) : bf(v);
}

extern "C" __global__ void sandwich(const u16* __restrict__ y, float* __restrict__ r,
                                    const float* __restrict__ post, const float* __restrict__ pre,
                                    u16* __restrict__ x, u16* __restrict__ tap, const float* gains) {
    float a[26], ss = 0;
    int t = threadIdx.x, off = blockIdx.x*6656+t;
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        a[j] = scaled(y[off+256*j],gains,blockIdx.x);
        ss += a[j]*a[j];
    }
    float z = inv(ss, 1.e-8f);
    ss = 0;
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        int p = off+256*j;
        r[p] = a[j] = r[p] + a[j]*z*post[t+256*j];
        if (tap) tap[blockIdx.x*33280+t+256*j] = rb(a[j]);
        ss += a[j]*a[j];
    }
    z = inv(ss, 1.e-5f);
    #pragma unroll
    for (int j = 0; j < 26; j++)
        x[off+256*j] = rb(a[j]*z*pre[t+256*j]);
}

extern "C" __global__ void swiglu(const u16* gu, u16* y) {
    int i = blockIdx.x*256 + threadIdx.x;
    int j = i + (i/19968)*19968;
    float a = bf(gu[j]);
    y[i] = rb(a * bf(gu[j+19968]) / (1.f + __expf(-a)));
}

// One warp per head. Global K/V use NVFP4 unit scale. Local K/V use a
// bounded BF16 ring with enough slack for an entire speculative block.
__device__ __forceinline__ void writekv_row(const u16* z, u16* query, u8* kv,
                                   const int* start, int local, int capacity,
                                   const float2* trig, const int* tree, const float* gains, int base) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x)/32;
    int r = idx/36-base, h = idx%36, d = threadIdx.x%32;
    int pos = *start + (tree ? tree[r] : r);
    const u16* src = z + (r+base)*8704 + h*128;
    float v[4], ss = 0;
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        v[j] = scaled(src[d+32*j],gains,r);
        ss += v[j]*v[j];
    }
    float norm = h < 34 ? rsqrtf(sum32(ss)/128.f + 1.e-5f)*(h<32 ? 3.87f : 1.f) : 1.f;
    if (local && h < 34) {
        #pragma unroll
        for (int j = 0; j < 2; j++) {
            float2 cs = trig[pos*64+d+32*j];
            float a = v[j];
            v[j] = a*cs.x - v[j+2]*cs.y;
            v[j+2] = a*cs.y + v[j+2]*cs.x;
        }
    }
    int slot = (*start+r) % capacity;
    int off = slot*512+(h-32)*128;
    if (local || h < 32) {
        u16* dest = h < 32 ? query+(r+base)*4096+h*128 : ((u16*)kv)+off;
        #pragma unroll
        for (int j = 0; j < 4; j++) dest[d+32*j] = rb(v[j]*norm);
    } else {
        __shared__ u16 tmp[4][128];
        auto row = tmp[threadIdx.x/32];
        for (int j = 0; j < 4; j++) row[d+32*j] = rb(v[j]*norm);
        __syncwarp();
        if (d < 8) {
            float m = 0;
            for (int j = 0; j < 16; j++) m = fmaxf(m, fabsf(bf(row[d*16+j])));
            u8 s = fp8(fmaxf(m/6.f, 1.f/512));
            int b = off/16+d;
            kv[capacity*256+b] = s;
            u64 data = 0;
            for (int j = 0; j < 8; j++) {
                int i = d*16+2*j;
                data |= u64(fp4(bf(row[i])/e4(s), bf(row[i+1])/e4(s))) << (8*j);
            }
            ((u64*)kv)[b] = data;
        }
    }
}

extern "C" __global__ void writekv(const u16* z, u16* query, u8* kv,
                                   const int* start, int local, int capacity,
                                   const float2* trig, const int* tree, const float* gains) {
    writekv_row(z,query,kv,start,local,capacity,trig,tree,gains,0);
}

// A 16-row target tile is partitioned into groups of four rows. Repeated
// entries can point at the same lane. "base" addresses its first tree node,
// while query, projection and merge use absolute rows of the packed tile.
struct DecodeLanes {
    u8* kv[4];
    const int* start[4];
    int cap[4], base[4];
};
extern "C" __global__ void writekv_lanes(const u16* z, u16* query, int local,
                     const float2* trig, const __grid_constant__ DecodeLanes lanes) {
    int k = blockIdx.x / 36;
    auto start = lanes.start[k];
    writekv_row(z,query,lanes.kv[k],start,local,lanes.cap[k],trig,start+17,nullptr,lanes.base[k]);
}

// Online softmax. A block owns a query head, with independent partial
// accumulators per warp. Rejected draft tokens are never in the prefix.
extern "C" __global__ void attend(const u16* query, const u8* kv, const u16* z,
                                   u16* out, const int* start, int local, int capacity,
                                   int draft, const int* tree) {
    int r = blockIdx.y, h = blockIdx.x;
    int lane = threadIdx.x%32, warp = threadIdx.x/32;
    int p = *start + (tree ? tree[r] : r);
    int first = local ? max(0, p-2047) : 0;
    int last = draft ? *start+15 : p;
    int base = r*4096+h*128+lane*4;
    float q[4], val[4] = {}, total = 0, high = -1.e30f;
    for (int i = 0; i < 4; i++) q[i] = bf(query[base+i]);
    #pragma unroll 4
    for (int t = first + warp; t <= last; t += 8) {
        int slot = tree && t >= *start ? *start + tree[16+r*16+(t-*start)] : t;
        // Short contexts and global attention never wrap. The local ring
        // for a longer context has 4096 slots.
        if (local) slot = capacity == 4096 ? (slot & 4095) : (slot % capacity);
        int offset = (slot*(draft ? 16 : 4) + (draft ? h/4 : h/16))*128 + lane*4;
        int voff = offset + (draft ? 1024 : 256);
        float k[4], v[4];
        if (local) {
            u64 kp = ((const u64*)kv)[offset/4], vp = ((const u64*)kv)[voff/4];
            #pragma unroll
            for (int i = 0; i < 4; i++) { k[i] = bf(kp>>(16*i)); v[i] = bf(vp>>(16*i)); }
        } else {
            unsigned kw = ((const u16*)kv)[offset/4], vw = ((const u16*)kv)[voff/4];
            float ks = e4(kv[capacity*256+offset/16]), vs = e4(kv[capacity*256+voff/16]);
            #pragma unroll
            for (int i = 0; i < 4; i++) { k[i] = e2(kw >> (4*i))*ks; v[i] = e2(vw >> (4*i))*vs; }
        }
        float score = 0;
        #pragma unroll
        for (int i = 0; i < 4; i++) score += q[i]*k[i];
        score = sum32(score) * 0.08838834764831845f;
        float next = fmaxf(high, score);
        float old = __expf(high-next), weight = __expf(score-next);
        total = total*old+weight;
        #pragma unroll
        for (int i = 0; i < 4; i++) val[i] = val[i]*old+weight*v[i];
        high = next;
    }
    __shared__ float hi[8], denom[8], parts[4][256];
    if (!lane) { hi[warp] = high; denom[warp] = total; }
    for (int i = 0; i < 4; i++) parts[i][threadIdx.x] = val[i];
    __syncthreads();
    if (warp) return;
    float m = hi[0];
    for (int w = 1; w < 8; w++) m = fmaxf(m,hi[w]);
    float d = 0, y[4] = {};
    #pragma unroll
    for (int w = 0; w < 8; w++) {
        float f = __expf(hi[w]-m);
        d += f*denom[w];
        for (int i = 0; i < 4; i++) y[i] += f*parts[i][32*w+lane];
    }
    for (int i = 0; i < 4; i++) {
        float gate = draft ? 1.f : 1.f/(1.f+__expf(-bf(z[r*8704+4608+h*128+4*lane+i])));
        out[base+i] = rb(y[i] / d * gate);
    }
}

// Sort finite logits by value, then prefer the lowest token ID on ties.
__device__ __forceinline__ u64 token_key(float x, unsigned i) {
    unsigned b=x==0.f ? 0u : __float_as_uint(x);
    unsigned ordered=(b & 0x80000000u) ? ~b : (b^0x80000000u);
    return (u64(ordered)<<32) | (0xffffffffu-i);
}

__device__ __forceinline__ u64 warp_winner(u64 key) {
    #pragma unroll
    for(int d=16;d;d>>=1) {
        u64 other=__shfl_xor_sync(0xffffffff,key,d);
        key=other>key ? other : key;
    }
    return key;
}

// One CTA per vocabulary stripe, followed by one warp per output row.
extern "C" __global__ void greedy_parts(const float* x,u64* parts){
    int t=threadIdx.x,row=blockIdx.y;
    u64 key=0;
    for(int i=blockIdx.x*256+t;i<202048;i+=64*256){
        float v=x[row*202048+i];
        u64 candidate=v > -1.e30f ? token_key(v,i) : 0;
        key=candidate>key ? candidate : key;
    }
    key=warp_winner(key);
    __shared__ u64 best[8];
    if(!(t&31)) best[t/32]=key;
    __syncthreads();
    if(t<32){
        key=warp_winner(best[t&7]);
        if(!t) parts[row*64+blockIdx.x]=key;
    }
}
extern "C" __global__ void greedy(const u64* parts,int* ids){
    int i=blockIdx.x*64+threadIdx.x;
    u64 a=parts[i],b=parts[i+32];
    u64 key=warp_winner(a>b ? a : b);
    if(!threadIdx.x) ids[blockIdx.x]=key ? int(0xffffffffu-unsigned(key)) : 0;
}

__device__ __forceinline__ float glimmer_softcap(float x) {
    constexpr float kMult = 0.19611613513818404f;
    constexpr float kCap = 20.0f;
    return kCap * tanhf((x * kMult) / kCap);
}

__device__ __forceinline__ u64 splitmix64(u64 x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ void bitonic_sort_512_desc(u64* data, int t) {
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = t ^ j;
            if (ixj > t) {
                bool desc = ((t & k) == 0);
                u64 a = data[t], b = data[ixj];
                if (desc ? (a < b) : (a > b)) {
                    data[t] = b;
                    data[ixj] = a;
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ unsigned float_order(float x) {
    unsigned b = (x == 0.f) ? 0u : __float_as_uint(x);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

// GPU softcapped top-k / top-p sampler with optional repetition penalty.
// Exact 4-pass 8-bit MSB radix select handles arbitrary finite FP32 logits
// (including sharp peaks, huge ranges, and ties) without range-fallback.
// cfg: [0]=seed_lo, [1]=seed_hi, [2]=anchor_position, [3]=top_k, [4]=temp_bits,
//      [5]=top_p_bits, [6]=rep_bits, [7]=recent_len
// status[row]: 0=ok, 1=non_finite, 2=fallback
extern "C" __global__ void sample_rows(
    const float* __restrict__ logits,
    const unsigned* __restrict__ cfg,
    const int* __restrict__ recent,
    int* __restrict__ ids,
    int* __restrict__ status,
    const int* __restrict__ tree,
    const int* __restrict__ candidates
) {
    constexpr int V = 202048;
    constexpr int BINS = 512;

    const int row = blockIdx.x;
    const int t = threadIdx.x;
    const int warp = t >> 5;
    const float* row_logits = logits + row * V;

    const u64 seed64 = u64(cfg[0]) | (u64(cfg[1]) << 32);
    // A draw belongs to a logical prediction position, independent of the
    // lane, tree width, physical row and number of earlier graph replays.
    const int depth = tree ? tree[row] : 0;
    const unsigned step = cfg[2] + depth;
    const int top_k = min(V, max(int(cfg[3]), 1));
    const float temp = __uint_as_float(cfg[4]);
    const float top_p = __uint_as_float(cfg[5]);
    const float rep = __uint_as_float(cfg[6]);
    const int history = min(128, max(int(cfg[7]), 0));
    const int recent_len = rep > 1.0f ? min(128, history + depth) : 0;
    const bool use_rep = (rep > 1.0f && recent_len > 0);
    const int pool = use_rep ? min(V, max(top_k, 256)) : top_k;

    if (pool > BINS || top_k > 256) {
        if (t == 0) { status[row] = 2; ids[row] = 200001; }
        return;
    }

    __shared__ unsigned s_whist[16][256];
    __shared__ unsigned s_prefix;
    __shared__ unsigned s_mask;
    __shared__ int s_need;
    __shared__ int s_bad;
    __shared__ int s_n_gt;
    __shared__ int s_n_eq;
    __shared__ int s_recent[128];
    __shared__ u64 s_cand[BINS];
    __shared__ double s_vals[256];
    __shared__ double s_probs[256];

    // The committed history already includes the anchor. Append only the
    // candidate path for this prediction, dropping the oldest excess IDs.
    if (t < recent_len) {
        int j = t + history + depth - recent_len;
        s_recent[t] = j < history ? recent[j]
            : candidates[tree[16 + row * 16 + 1 + j - history]];
    }
    s_cand[t] = 0ULL;
    if (t == 0) {
        s_prefix = 0u;
        s_mask = 0u;
        s_need = pool;
        s_bad = 0;
        s_n_gt = 0;
        s_n_eq = 0;
    }
    __syncthreads();

    // 4-pass MSB-to-LSB 8-bit radix select for the exact pool-th largest float.
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        const unsigned pfx = s_prefix;
        const unsigned msk = s_mask;

        for (int b = t; b < 16 * 256; b += BINS) {
            (&s_whist[0][0])[b] = 0u;
        }
        __syncthreads();

        int local_bad = 0;
        for (int i = t; i < V; i += BINS) {
            float v = row_logits[i];
            if (pass == 0 && !isfinite(v)) {
                local_bad = 1;
                continue;
            }
            unsigned ord = float_order(v);
            if ((ord & msk) == pfx) {
                atomicAdd(&s_whist[warp][(ord >> shift) & 255u], 1u);
            }
        }
        if (pass == 0 && __syncthreads_or(local_bad)) {
            if (t == 0) { status[row] = 1; ids[row] = 200001; }
            return;
        }
        __syncthreads();

        if (t < 256) {
            unsigned sum = 0u;
            #pragma unroll
            for (int w = 0; w < 16; ++w) sum += s_whist[w][t];
            s_whist[0][t] = sum;
        }
        __syncthreads();

        if (t == 0) {
            int rem = s_need;
            for (int b = 255; b >= 0; --b) {
                int cnt = int(s_whist[0][b]);
                if (cnt >= rem) {
                    s_prefix = pfx | (unsigned(b) << shift);
                    s_mask = msk | (0xffu << shift);
                    s_need = rem;
                    break;
                }
                rem -= cnt;
            }
        }
        __syncthreads();
    }

    const unsigned thresh_ord = s_prefix;

    // Single gather pass: strictly-above fills from 0 upward (< pool),
    // exact ties fill from BINS-1 downward (up to pool slots total).
    for (int i = t; i < V; i += BINS) {
        float v = row_logits[i];
        unsigned ord = float_order(v);
        if (ord > thresh_ord) {
            int pos = atomicAdd(&s_n_gt, 1);
            if (pos < pool) {
                s_cand[pos] = token_key(glimmer_softcap(v), unsigned(i));
            }
        } else if (ord == thresh_ord) {
            int pos = atomicAdd(&s_n_eq, 1);
            if (pos < pool) {
                s_cand[BINS - 1 - pos] = token_key(glimmer_softcap(v), unsigned(i));
            }
        }
    }
    __syncthreads();

    bitonic_sort_512_desc(s_cand, t);

    if (use_rep) {
        if (t < pool) {
            unsigned tok_id = 0xffffffffu - unsigned(s_cand[t]);
            float sc = glimmer_softcap(row_logits[tok_id]);
            for (int r = 0; r < recent_len; ++r) {
                if (int(tok_id) == s_recent[r]) {
                    sc = (sc > 0.0f) ? (sc / rep) : (sc * rep);
                    break;
                }
            }
            s_cand[t] = token_key(sc, tok_id);
        } else {
            s_cand[t] = 0ULL;
        }
        __syncthreads();
        bitonic_sort_512_desc(s_cand, t);
    }

    if (t == 0) {
        const int k = min(top_k, 256);
        for (int i = 0; i < k; ++i) {
            unsigned tok_id = 0xffffffffu - unsigned(s_cand[i]);
            double val = double(row_logits[tok_id]) * 0.19611613513818404;
            val = 20.0 * tanh(val / 20.0);
            if (use_rep) {
                for (int r = 0; r < recent_len; ++r) {
                    if (int(tok_id) == s_recent[r]) {
                        val = (val > 0.0) ? (val / double(rep)) : (val * double(rep));
                        break;
                    }
                }
            }
            s_vals[i] = val;
        }
        double v0 = s_vals[0];
        double sum = 0.0;
        double inv_t = 1.0 / double(temp);
        for (int i = 0; i < k; ++i) {
            double p = exp((s_vals[i] - v0) * inv_t);
            s_probs[i] = p;
            sum += p;
        }
        double inv_sum = 1.0 / sum;
        int cutoff = k;
        if (top_p < 1.0f) {
            double cdf = 0.0;
            for (int i = 0; i < k; ++i) {
                double p = s_probs[i] * inv_sum;
                s_probs[i] = p;
                cdf += p;
                if (cdf >= double(top_p)) {
                    cutoff = i + 1;
                    break;
                }
            }
            double keep = 0.0;
            for (int i = 0; i < cutoff; ++i) keep += s_probs[i];
            inv_sum = 1.0 / keep;
        } else {
            for (int i = 0; i < k; ++i) s_probs[i] *= inv_sum;
            inv_sum = 1.0;
        }
        u64 rng = splitmix64(seed64 ^ (u64(step) * 0xd6e8feb86659fd93ULL));
        double u = double(rng >> 11) * (1.0 / 9007199254740992.0);
        double cdf = 0.0;
        int chosen_idx = cutoff - 1;
        for (int i = 0; i < cutoff; ++i) {
            cdf += s_probs[i] * inv_sum;
            if (cdf > u) {
                chosen_idx = i;
                break;
            }
        }
        ids[row] = int(0xffffffffu - unsigned(s_cand[chosen_idx]));
        status[row] = 0;
    }
}

// DFlash-2. Use the five target taps only for committed prefix K/V.
// Apply the per-token cuBLASLt gain to the draft's long FC and KV
// projections. Both widths are multiples of 512, even on partial chunks.
extern "C" __global__ void draft_gain(u16* y, const float* gain, int n) {
    int i=blockIdx.x*64+threadIdx.x;
    float scale=gain[i/(n/8)];
    uint4 v=((uint4*)y)[i];
    #pragma unroll
    for(int j=0;j<8;j++) ((u16*)&v)[j]=rb(bf(((u16*)&v)[j])*scale);
    ((uint4*)y)[i]=v;
}

extern "C" __global__ void rmsdraft(const void* x, const float* weight, u16* y, int fp32) {
    int t = threadIdx.x, offset = blockIdx.x*6656+t;
    float a[26], ss = 0;
    for (int j=0;j<26;j++) {
        int p = offset+256*j;
        a[j] = fp32 ? ((const float*)x)[p] : bf(((const u16*)x)[p]);
        ss += a[j]*a[j];
    }
    float z = inv(ss,1.e-5f);
    for (int j=0;j<26;j++) y[offset+256*j] = rb(a[j]*z*weight[t+256*j]);
}

__device__ __forceinline__ void draft_kv_row(const u16* raw, u16* q, u16* kv, const float* qw,
                                            const float* kw, const float2* trig, const int* start,
                                            int cap, int commit, int base=0) {
    int r = blockIdx.y-base, h = blockIdx.x, d = threadIdx.x;
    int pos = *start+r+(commit ? commit-1 : 0), heads = commit ? 8 : 40;
    bool isq = !commit && h < 32;
    const u16* src = raw + (r*(heads+8)+h)*128;
    const float* gain = isq ? qw : kw;
    float a = bf(src[d]), b = bf(src[d+64]);
    __shared__ float part[2];
    float ss = sum32(a*a+b*b);
    if (!(d%32)) part[d/32] = ss;
    __syncthreads();
    float z = rsqrtf((part[0]+part[1])/128.f + 1.e-5f);
    float2 cs = trig[pos*64+d];
    a *= z*gain[d]; b *= z*gain[d+64];
    u16* dest = isq ? q+r*4096+h*128 : kv+(pos%cap)*2048+(h%8)*128;
    dest[d] = rb(a*cs.x-b*cs.y);
    dest[d+64] = rb(a*cs.y+b*cs.x);
    if (!isq) {
        dest[d+1024] = src[d+1024];
        dest[d+1088] = src[d+1088];
    }
}

extern "C" __global__ void draftkv(const u16* raw, u16* q, u16* kv, const float* qw,
                                    const float* kw, const float2* trig, const int* start,
                                    int cap, int commit) {
    draft_kv_row(raw,q,kv,qw,kw,trig,start,cap,commit);
}

// Independent rings share a launch, never positions or acceptance counts.
struct DraftLanes {
    u16* kv[4];
    const int* start[4];
    const int* count[4];
    int cap[4], base[4], width[4];
};
extern "C" __global__ void draftkv_lanes(const u16* raw, u16* q, const float* qw,
        const float* kw, const float2* trig, const __grid_constant__ DraftLanes lanes) {
    int k=blockIdx.y/4, base=lanes.base[k];
    draft_kv_row(raw+base*6144,q+base*4096,lanes.kv[k],qw,kw,trig,
                 lanes.start[k],lanes.cap[k],0,base);
}
extern "C" __global__ void commit_lanes(const u16* raw, const float* kw,
        const float2* trig, const __grid_constant__ DraftLanes lanes) {
    int k=blockIdx.y/4, base=lanes.base[k];
    if (int(blockIdx.y)-base >= *lanes.count[k]) return;
    draft_kv_row(raw+base*2048,nullptr,lanes.kv[k],nullptr,kw,trig,
                 lanes.start[k],lanes.cap[k],1,base);
}

// The projection uses a fixed 16-row MMA tile. Only the accepted prefix
// can be written into the assistant's circular cache on graph replay.
extern "C" __global__ void commit_kv(const u16* raw, u16* kv, const float* kw,
                                     const float2* trig, const int* start,
                                     int cap, const int* count) {
    if(blockIdx.y >= *count) return;
    draft_kv_row(raw,nullptr,kv,nullptr,kw,trig,start,cap,1);
}

// Each 16x8 tile reads contiguous fragments for the draft convolution.
extern "C" __global__ void dense16(const uint2* w, const uint4* x, u16* out, int n) {
    int lane=threadIdx.x%32;
    int group=blockIdx.x,warp=threadIdx.x/32;
    float c0=0,c1=0,c2=0,c3=0;
    #pragma unroll 4
    for(int i=warp;i<416;i+=4){
        auto p=x[i*32+lane];
        auto q=w[(group*416+i)*32+lane];
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
            : "r"(p.x), "r"(p.y), "r"(p.z), "r"(p.w), "r"(q.x), "r"(q.y));
    }
    __shared__ float4 parts[128];
    parts[threadIdx.x]=make_float4(c0,c1,c2,c3);
    __syncthreads();
    if(warp) return;
    for(int t=1;t<4;t++){
        auto s=parts[t*32+lane];
        c0+=s.x;c1+=s.y;c2+=s.z;c3+=s.w;
    }
    int j = (lane/4)*n+group*8+2*(lane%4);
    out[j] = rb(c0); out[j+1] = rb(c1);
    out[j+8*n] = rb(c2); out[j+8*n+1] = rb(c3);
}
extern "C" __global__ void mix(const u16* x, const u16* proj, const float* base,
                               u16* out, float* residual, int side) {
    int i = blockIdx.x*256+threadIdx.x;
    int r = i/6656, k = i%6656;
    auto p = proj+(r*4+side*2)*416 + k/16;
    auto f = base+side*13312+k;
    float value = bf(x[i])*(bf(p[0])+f[0]);
    if (r) value += bf(x[i-6656])*(bf(p[416])+f[6656]);
    if (side) residual[i] += value;
    else out[i] = rb(value);
}

// Reorder the MLP once at load time. Adjacent lanes fetch adjacent
// uint4 fragments instead of issuing four strided 32-bit loads.
extern "C" __global__ void reorder4(const unsigned* raw, const unsigned* scales,
                                    uint4* weights, unsigned* packed, int k) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int tile = idx/32, g = idx/4%8, lane = idx%4;
    int i = tile%(k/64), r = tile/(k/64)*16+g;
    auto a = raw+r*(k/8)+8*i+lane;
    weights[idx] = make_uint4(a[0],a[k],a[4],a[k+4]);
    if (lane<2) packed[tile*16+2*g+lane] = scales[(r+8*lane)*(k/64)+i];
}

__device__ inline void dot4(float* c, uint4 a, const unsigned* b, unsigned sa, unsigned sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b[0]), "r"(b[4]), "r"(sa), "r"(sb));
}

extern "C" __global__ void packed4(const uint4* w, const unsigned* ws, const unsigned* x,
                                   const unsigned* xs, const float* alpha, u16* out,
                                   int rows, int n, int k) {
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int col = blockIdx.y*16, g = threadIdx.x/4%8, t = threadIdx.x%4;
    int ar = warp*16+g;
    int b0 = min(col+g,rows-1), b1 = min(col+g+8,rows-1);
    float c[8]={};
    int nk = k/64;
    #pragma unroll 4
    for (int i=0;i<nk;i++) {
        int tile = warp*nk+i;
        uint4 a = w[tile*32+threadIdx.x%32];
        unsigned sa = ws[tile*16+g*2+(t&1)];
        dot4(c,a,x+(b0*nk+i)*8+t,sa,xs[b0*nk+i]);
        if (col+8<rows) dot4(c+4,a,x+(b1*nk+i)*8+t,sa,xs[b1*nk+i]);
    }
    #pragma unroll
    for (int i=0;i<8;i++) {
        int r = col + 2*t + (i&1) + (i/4)*8;
        int j = ar + (i&2)*4;
        if (r < rows) out[r*n+j] = rb(c[i]*alpha[j]);
    }
}

extern "C" __global__ void choose(const float* logits, const int* options, const int* anchor,
                                  const u16* proj, const u16* pred, const u16* succ, int* ids) {
    int lane=threadIdx.x%32, candidate=threadIdx.x/32;
    __shared__ float scores[16];
    __shared__ int prev;
    if (!threadIdx.x) prev = ids[0] = anchor[0];
    __syncthreads();
    for (int i=1;i<16;i++) {
        int tok=options[(i-1)*16+candidate];
        float v=0;
        for (int d=lane;d<256;d+=32)
            v+=bf(proj[i*256+d])*bf(pred[prev*256+d])*bf(succ[tok*256+d]);
        v=sum32(v);
        if (!lane) scores[candidate]=v+logits[i*202048+tok];
        __syncthreads();
        if (!threadIdx.x) {
            int idx=0;
            for (int j=1;j<16;j++) if (scores[j]>scores[idx]) idx=j;
            prev=ids[i]=options[(i-1)*16+idx];
        }
        __syncthreads();
    }
}

// The BF16 path places token rows in operand A and eight model channels
// in operand B. Each packed vector is reused across sixteen input tokens.
extern "C" __global__ void reorder16(const u8* raw, const unsigned* scales,
                                     uint2* weights, unsigned* packed, int k) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    int tile = idx/32, g = idx/4%8, lane = idx%4;
    int i = tile%(k/64), r = tile/(k/64)*8+g;
    auto a = raw+r*(k/2)+32*i+lane;
    unsigned lo=0,hi=0;
    #pragma unroll
    for (int j=0;j<4;j++) {
        lo |= unsigned(a[8*j]) << (8*j);
        hi |= unsigned(a[8*j+4]) << (8*j);
    }
    weights[idx] = make_uint2(lo,hi);
    if (!lane) packed[tile*8+g] = scales[r*(k/64)+i];
}

extern "C" __global__ void packed16(const uint2* w, const unsigned* ws,
                                    const float* mult, const unsigned* x, u16* out,
                                    int rows, int n, int k) {
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int g = threadIdx.x/4%8, t = threadIdx.x%4;
    int col = warp*8+g, base = blockIdx.y*16;
    int a0 = min(base+g,rows-1), a1 = min(base+g+8,rows-1);
    float c0=0,c1=0,c2=0,c3=0;
    int nk = k/64;
    float alpha = mult[col];
    #pragma unroll 2
    for (int i=0;i<nk;i++) {
        int tile = warp*nk+i;
        uint2 data = w[tile*32+threadIdx.x%32];
        unsigned scale = ws[tile*8+g];
        #pragma unroll
        for (int j=0;j<4;j++) {
            float s = e4(scale>>(8*j))*alpha;
            unsigned b0 = pair(data.x>>(8*j),s), b1 = pair(data.y>>(8*j),s);
            auto p = x+(a0*nk+i)*32+8*j+t;
            auto q = x+(a1*nk+i)*32+8*j+t;
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                : "r"(p[0]), "r"(q[0]), "r"(p[4]), "r"(q[4]), "r"(b0), "r"(b1));
        }
    }
    int r = base+g, b = warp*8+2*t;
    if (r < rows) { out[r*n+b]=rb(c0); out[r*n+b+1]=rb(c1); }
    if (r+8 < rows) { out[(r+8)*n+b]=rb(c2); out[(r+8)*n+b+1]=rb(c3); }
}

// Exact top-16 over each partition and then over their union. Pack a
// descending logit and ascending token ID into one sortable 64-bit key.
extern "C" __global__ void shortlist(const float* logits, u64* tmp, int* ids, int merge,
                                     const int* order, int active) {
    int row = blockIdx.y+1, t = threadIdx.x;
    __shared__ u64 keys[8];
    int base = blockIdx.x*256, index = base+t;
    u64 best[16] = {};
    int count = merge ? 64*16 : active;
    int stride = merge ? 256 : 64*256;
    for (int i=index; i<count; i+=stride) {
        u64 v;
        if (merge) v = tmp[(row-1)*1024+i];
        else {
            // Excluded logits belong to a previous pass and must never compete.
            int id = order ? order[i] : i;
            float x = logits[row*202048+id];
            v = token_key(x,id);
        }
        #pragma unroll
        for (int j=0;j<16;j++) {
            u64 prev=best[j];
            best[j] = v>prev ? v : prev;
            v = v>prev ? prev : v;
        }
    }
    for (int j=0;j<16;j++) {
        // Reduce each warp locally, then merge its eight winners in warp 0.
        u64 top = warp_winner(best[0]);
        if (!(t&31)) keys[t/32]=top;
        __syncthreads();
        if (t<32) {
            top=keys[t&7];
            #pragma unroll
            for(int d=4;d;d>>=1) {
                u64 peer=__shfl_xor_sync(0xffffffff,top,d);
                top=peer>top ? peer : top;
            }
            if(!t) keys[0]=top;
        }
        __syncthreads();
        top=keys[0];
        if (!t) {
            if (merge) ids[(row-1)*16+j] = int(0xffffffffu-unsigned(top));
            else tmp[(row-1)*1024+blockIdx.x*16+j] = top;
        }
        if (best[0]==top) {
            #pragma unroll
            for (int k=1;k<16;k++) best[k-1]=best[k];
            best[15]=0;
        }
        __syncthreads();
    }
}

// Prefill uses 64 rows per weight fetch. Keep decode's accumulator order.
extern "C" __global__ void wide4(const uint4* w, const unsigned* ws, const unsigned* x,
                                 const unsigned* xs, const float* alpha, u16* out,
                                 int rows, int n, int k) {
    int warp = (blockIdx.x*blockDim.x+threadIdx.x)/32;
    int col = blockIdx.y*64, g = threadIdx.x/4%8, t = threadIdx.x%4;
    int ar = warp*16+g;
    float c[32]={};
    int nk = k/64;
    #pragma unroll 2
    for (int i=0;i<nk;i++) {
        int tile = warp*nk+i;
        uint4 a = w[tile*32+threadIdx.x%32];
        unsigned sa = ws[tile*16+g*2+(t&1)];
        #pragma unroll
        for (int j=0;j<8;j++) {
            int b = min(col+8*j+g,rows-1);
            dot4(c+4*j,a,x+(b*nk+i)*8+t,sa,xs[b*nk+i]);
        }
    }
    #pragma unroll
    for (int i=0;i<32;i++) {
        int r = col + 2*t + (i&1) + (i/4)*8;
        int j = ar + (i&2)*4;
        if (r < rows) out[r*n+j] = rb(c[i]*alpha[j]);
    }
}

// Score all possible predecessor choices in parallel, for 15 positions.
extern "C" __global__ void edges16(const float* logits, const int* options,
                                  const int* anchor, const u16* proj, const u16* pred,
                                  const u16* succ, float* edges) {
    int d=blockIdx.y, parent=blockIdx.x, candidate=threadIdx.x/32, lane=threadIdx.x%32;
    int prev=d ? options[(d-1)*16+parent] : *anchor;
    int tok=options[d*16+candidate];
    float score=0;
    #pragma unroll
    for(int i=lane;i<256;i+=32)
        score+=bf(proj[(d+1)*256+i])*bf(pred[prev*256+i])*bf(succ[tok*256+i]);
    score=sum32(score);
    if(!lane) {
        if(!parent) edges[d*272+candidate]=float(tok);
        edges[d*272+16+16*parent+candidate]=score+logits[(d+1)*202048+tok];
    }
}

// The prompt index groups continuation offsets by a hash of three IDs.
// Verify every suffix against the actual IDs and break ties by latest offset.
// Bucket offsets are ascending, so the first 16-token match group suffices.
__device__ __forceinline__ int continuation(const int* index, const int* end) {
    constexpr unsigned mask=0xffffffffu;
    unsigned key=((unsigned(end[-3])*257u+end[-2])*257u+end[-1])&65535u;
    int first=index[key], upper=index[key+1];
    const int* prompt=index+65537;
    const int* positions=prompt+index[65536]+3;
    int best=0;
    for(int i=upper-1;i>=first;i-=32){
        int j=i-int(threadIdx.x), len=0;
        if(j>=first){
            int p=positions[j];
            while(len<16 && len<p && prompt[p-len-1]==end[-len-1]) ++len;
            // Context capacity is at most 2^20 tokens.
            if(len>=3) best=max(best,(len<<20)|p);
        }
        if(__any_sync(mask,len==16)) break;
    }
    #pragma unroll
    for(int d=16;d;d>>=1) best=max(best,__shfl_xor_sync(mask,best,d));
    return best;
}

// Each rank owns a queue across all earlier parents. The prompt path uses
// one extra rank for a copy missing from the assistant's top sixteen.
template<bool Copy>
__device__ __forceinline__ void rank_tree(const float* lattice, int* ids, int* layout,
                                          const int* control, const int* index, int calibration=100, int nodes=16) {
    constexpr unsigned mask=Copy ? 0xffffffffu : 0xffffu;
    constexpr int width=Copy ? 32 : 16;
    __shared__ int tail[32], extra[16];
    int lane=threadIdx.x;
    double queue[15];
    int rank=0,depth=0;
    double mass=1.0, advance=1.0;
    int remaining=control ? control[0] : 16;
    int average=control ? control[1] : 1024;
    if(lane<16){
        if constexpr(Copy) tail[lane]=layout[lane];
        layout[lane]=0;
        layout[16+lane]=0;
    }
    __syncwarp(mask);
    for(int j=1;j<nodes;j++) {
        int off=depth*272;
        double score=lattice[off+16+rank*16+(lane&15)];
        double top=score;
        #pragma unroll
        for(int b=8;b;b>>=1) top=fmax(top,__shfl_xor_sync(mask,top,b,16));
        double temp=Copy ? 1.4 : (rank ? 2.2 : (depth ? 1.4 : 1.6));
        int scale=calibration==0 ? (average<=1152 ? 90 : 100) : calibration;
        if(scale!=100) temp*=scale*0.01;
        double p=exp((score-top)/temp);
        double total=p;
        #pragma unroll
        for(int b=8;b;b>>=1) total+=__shfl_xor_sync(mask,total,b,16);
        int token=int(lattice[off+(lane&15)]);
        if constexpr(Copy){
            if(lane<=depth) tail[16+lane]=ids[layout[16*j+lane]];
            __syncwarp(mask);
            int match=continuation(index,tail+17+depth);
            int copy=match ? index[65537+(match&0xfffff)] : -1;
            bool found=__any_sync(mask,token==copy);
            if(lane==16) extra[j-1]=copy;
            if(lane>=16){
                token=(lane==16 && !found) ? copy : -1;
                p=0;
            }
            if(match){
                double bonus=(match>>20)>=6 ? total : total*0.1;
                if(token==copy) p+=bonus;
                total+=bonus;
            }
        } else {
            if(!depth && average<=640 && 1.0/total<0.55) advance=0.95;
            if(depth+1>=remaining) mass=0;
        }
        queue[j-1]=(token<0 || token==200001 || token==200008) ? -1.0 : (mass/total)*p;
        double best=-1.0;
        int key=512;
        for(int a=0;a<j;a++){
            if(queue[a]>best){best=queue[a];key=a*width+lane;}
        }
        #pragma unroll
        for(int b=width/2;b;b>>=1){
            double peer=__shfl_xor_sync(mask,best,b,width);
            int other=__shfl_xor_sync(mask,key,b,width);
            if(peer>best || (peer==best && other<key)){best=peer;key=other;}
        }
        int parent=key/width;
        rank=key%width;
        if(lane==rank) queue[parent]=-1.0;
        mass=best*advance;
        int d=layout[parent];
        if constexpr(Copy) __syncwarp(mask);
        if(!lane){
            ids[j]=(Copy && rank==16) ? extra[parent] : int(lattice[d*272+rank]);
            layout[j]=d+1;
        }
        rank&=15;
        depth=d+1;
        if(lane<16) layout[16+j*16+lane]=lane<=d ? layout[16+parent*16+lane] : (lane==depth ? j : 0);
        __syncwarp(mask);
    }
}
extern "C" __global__ void proposal_tree(const float* lattice,int* ids,int* layout,const int* control) {
    rank_tree<false>(lattice,ids,layout,control,nullptr);
}
// Only the packed prefix of each lane has vocabulary scores.
extern "C" __global__ void proposal_narrow(const float* lattice,int* ids,int* layout,
                                          const int* control,int width) {
    rank_tree<false>(lattice,ids,layout,control,nullptr,100,width);
}
extern "C" __global__ void calibrated_tree(const float* lattice,int* ids,int* layout,const int* control,int calibration) {
    rank_tree<false>(lattice,ids,layout,control,nullptr,calibration);
}
extern "C" __global__ void prompt_tree(const float* lattice,int* ids,int* layout,const int* index) {
    rank_tree<true>(lattice,ids,layout,nullptr,index);
}

// Each lane holds one tree node. Return the target predictions, including
// the final bonus token. Cache rows correspond to inputs, not predictions.
// control holds remaining budget and a Q8 moving average of tokens per pass.
__device__ __forceinline__ void accept_nodes(const int* ids, const int* layout,
                                      const int* pred, int* path, int* packet, int* control,int width) {
    constexpr unsigned mask=0xffffu;
    int lane=threadIdx.x;
    int depth=layout[lane];
    int parent=lane ? layout[16+lane*16+depth-1] : -1;
    int candidate=ids[lane], prediction=lane<width ? pred[lane] : 0;
    int limit=min(width, __shfl_sync(mask, lane ? 0 : control[0], 0, 16));
    int node=0, count=0;
    while(count<limit) {
        int token=__shfl_sync(mask,prediction,node,16);
        if(lane==count) {
            path[count]=node;
            packet[1+count]=token;
        }
        ++count;
        if(token==200001 || token==200008) break;
        unsigned children=__ballot_sync(mask,lane<width && parent==node && candidate==token);
        if(!children) break;
        node=__ffs(children)-1;
    }
    if(!lane) {
        path[16]=count;
        packet[0]=count;
        control[0]-=count;
        control[1]=(3*control[1]+256*count+2)/4;
    }
}
extern "C" __global__ void accept_tree(const int* ids,const int* layout,const int* pred,
                                      int* path,int* packet,int* control) {
    accept_nodes(ids,layout,pred,path,packet,control,16);
}
extern "C" __global__ void accept_narrow(const int* ids,const int* layout,const int* pred,
                                       int* path,int* packet,int* control,int width) {
    accept_nodes(ids,layout,pred,path,packet,control,width);
}

extern "C" __global__ void accept_pack(const int* ids,const int* layout,const int* pred,
                                      int* path,int* packet,int* control,int width,int* packed,int offset) {
    accept_nodes(ids,layout,pred,path,packet,control,width);
    __syncwarp(0xffffu);
    int j=threadIdx.x;
    if(j<width) packed[offset+j]=offset+path[min(j,max(0,path[16]-1))];
    if(!offset && !j) packed[16]=16;
}

extern "C" __global__ void phase_clock(unsigned long long* times,int index) {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    times[index]=t;
}

// Every thread owns one column. Strictly increasing source rows make
// forward compaction safe even at the local ring boundary.
extern "C" __global__ void compact_path(unsigned** caches, unsigned* taps, const int* pos,
                                       const int* path, int used, int local_cap, int ctx) {
    int block=blockIdx.x, col=threadIdx.x;
    if(!used) used=path[16];
    if(used<=1 || path[used-1]==used-1) return;
    if (block>=52) {
        int c=(block-52)*256+col;
        if(c>=16640) return;
        for(int j=1;j<used;j++) taps[j*16640+c]=taps[path[j]*16640+c];
        return;
    }
    bool local=(block%4)!=3;
    int cap=local ? local_cap : ctx;
    if(!local && col>=72) return;
    int stride=local ? 256 : (col<64 ? 64 : 8);
    auto data=caches[block]+col;
    if(!local && col>=64) data+=ctx*64-64;
    for(int j=1;j<used;j++) {
        int from=(*pos+path[j])%cap, to=(*pos+j)%cap;
        data[to*stride]=data[from*stride];
    }
}

// A 16-token activation tile: coalesce both B operands of the warp.
extern "C" __global__ void interleave4(const unsigned* x, const unsigned* xs,
                                      uint4* out, unsigned* os, int rows, int k) {
    int idx = blockIdx.x*blockDim.x + threadIdx.x, nk=k/64;
    int tile=idx/32, g=idx/4%8, t=idx%4;
    int r=tile/nk*16+g, i=tile%nk;
    int b=min(r,rows-1)*nk+i, d=min(r+8,rows-1)*nk+i;
    out[idx]=make_uint4(x[8*b+t],x[8*b+t+4],x[8*d+t],x[8*d+t+4]);
    if(t<2) os[tile*16+2*g+t]=xs[t?d:b];
}

__device__ __forceinline__ void block4(float* c, uint4 a, unsigned b, unsigned b2, unsigned sa, unsigned sb) {
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b), "r"(b2), "r"(sa), "r"(sb));
}

template<int A, int B>
__device__ __forceinline__ void tiles4(const uint4* w, const unsigned* ws, const uint4* x,
                                   const uint2* xs, const float* alpha, u16* out,
                                   int rows, int n, int k) {
    int warp=(blockIdx.x*blockDim.x+threadIdx.x)/32, lane=threadIdx.x%32;
    int base=blockIdx.y*B, g=lane/4, t=lane%4, nk=k/64;
    // The decode tile streams through the weight matrix once. Give the
    // shared activation tile cache priority over weight and scale traffic.
    constexpr bool stream=A==1 && B==1;
    constexpr int unroll=stream ? 4 : 2;
    float c[A][B][8]={};
    #pragma unroll unroll
    for(int i=0;i<nk;i++) {
        uint4 weights[A], inputs[B];
        unsigned sa[A];
        uint2 sb[B];
        #pragma unroll
        for(int a=0;a<A;a++) {
            int tile=(warp*A+a)*nk+i;
            auto wp=w+tile*32+lane;
            auto sp=ws+tile*16+g*2+(t&1);
            weights[a]=stream ? __ldcs(wp) : *wp;
            sa[a]=stream ? __ldcs(sp) : *sp;
        }
        #pragma unroll
        for(int b=0;b<B;b++) {
            int tile=min(base+b,(rows-1)/16)*nk+i;
            inputs[b]=x[tile*32+lane];
            sb[b]=xs[tile*8+g];
        }
        #pragma unroll
        for(int a=0;a<A;a++) {
            #pragma unroll
            for(int b=0;b<B;b++) {
                block4(c[a][b],weights[a],inputs[b].x,inputs[b].y,sa[a],sb[b].x);
                block4(c[a][b]+4,weights[a],inputs[b].z,inputs[b].w,sa[a],sb[b].y);
            }
        }
    }
    #pragma unroll
    for(int a=0;a<A;a++) {
        #pragma unroll
        for(int b=0;b<B;b++) {
            #pragma unroll
            for(int i=0;i<8;i++) {
                int r=(base+b)*16+2*t+(i&1)+(i/4)*8;
                int j=(warp*A+a)*16+g+(i&2)*4;
                if(r<rows) out[r*n+j]=rb(c[a][b][i]*alpha[j]);
            }
        }
    }
}
#define TILE4(N,M) extern "C" __global__ void tile4_##N##_##M(const uint4* w,const unsigned* ws,const uint4* x,const uint2* xs,const float* a,u16* y,int rows,int n,int k){ tiles4<N/64,M/16>(w,ws,x,xs,a,y,rows,n,k); }
TILE4(64,16)
TILE4(128,64)
TILE4(128,128)

// A second FP4 value approximates the activation rounding error. Both
// products share one weight read. Replicate the last input row for a partial
// tile, including single-token greedy decoding without the assistant.
__device__ __forceinline__ void pack_residual(float* v, unsigned* q, u8* scales, int k, int r, int j) {
    #pragma unroll
    for(int b=0;b<2;b++){
        float m=0;
        #pragma unroll
        for(int a=0;a<16;a++) m=fmaxf(m,fabsf(v[a]));
        float global=b?1.f/64:1.f/8;
        u8 s=fp8(fmaxf(m/(6.f*global),1.f/512));
        int tile=b*(k/64)+j/4;
        scales[tile*64+r%8*8+r/8*4+j%4]=s;
        float d=e4(s)*global, inv=__frcp_rn(d);
        u64 packed=0;
        #pragma unroll
        for(int a=0;a<8;a++){
            u8 pair=fp4(v[2*a]*inv,v[2*a+1]*inv);
            packed|=u64(pair)<<(8*a);
            if(!b){ v[2*a]-=e2(pair)*d; v[2*a+1]-=e2(pair>>4)*d; }
        }
        int pos=tile*128+r%8*16+j%2*8+r/8*2+j%4/2;
        q[pos]=unsigned(packed);q[pos+4]=unsigned(packed>>32);
    }
}

extern "C" __global__ void residual_pack(const uint4* x, unsigned* q, u8* scales,int k,int gated,int rows){
    int i=blockIdx.x*blockDim.x+threadIdx.x, groups=k/16;
    int r=i/groups,j=i%groups;
    int start=2*(min(r,rows-1)*groups*(gated+1)+j);
    uint4 data[2]={x[start],x[start+1]},up[2];
    if(gated){up[0]=x[start+groups*2];up[1]=x[start+groups*2+1];}
    float v[16];
    #pragma unroll
    for(int a=0;a<16;a++){
        float u=bf(((u16*)data)[a]);
        v[a]=gated ? u*bf(((u16*)up)[a])/(1.f+__expf(-u)) : u;
    }
    pack_residual(v,q,scales,k,r,j);
}

// Each warp owns paired gate/up output tiles. Keep both BF16 rounding
// boundaries, then write the down projection's two FP4 planes directly.
extern "C" __global__ void draft_swiglu_pack(const uint4* w,const unsigned* ws,
        const uint4* x,const uint2* xs,const float* mult,unsigned* out,u8* scales,int ff,int k){
    int warp=threadIdx.x/32,lane=threadIdx.x%32,g=lane/4,t=lane%4;
    int group=blockIdx.x*(blockDim.x/32)+warp,nk=k/64;
    float c[2][2][8]={};
    #pragma unroll 2
    for(int i=0;i<nk;i++){
        #pragma unroll
        for(int p=0;p<2;p++){
            int tile=(group+p*(ff/16))*nk+i;
            auto a=__ldcs(w+tile*32+lane);
            unsigned sa=__ldcs(ws+tile*16+g*2+(t&1));
            #pragma unroll
            for(int b=0;b<2;b++){
                auto u=x[(b*nk+i)*32+lane];
                auto s=xs[(b*nk+i)*8+g];
                block4(c[p][b],a,u.x,u.y,sa,s.x);
                block4(c[p][b]+4,a,u.z,u.w,sa,s.y);
            }
        }
    }
    __shared__ float activated[4][16][17];
    #pragma unroll
    for(int i=0;i<8;i++){
        int r=2*t+(i&1)+(i/4)*8,j=g+(i&2)*4;
        float uv[2];
        #pragma unroll
        for(int p=0;p<2;p++){
            float z=(c[p][0][i]+c[p][1][i]*0.125f)*0.125f;
            uv[p]=bf(rb(z*mult[group*16+j+p*ff]));
        }
        activated[warp][r][j]=uv[0]*uv[1]/(1.f+__expf(-uv[0]));
    }
    __syncwarp();
    if(lane<16){
        float v[16];
        #pragma unroll
        for(int j=0;j<16;j++) v[j]=activated[warp][lane][j];
        pack_residual(v,out,scales,ff,lane,group);
    }
}

template<int S,typename Out> __device__ __forceinline__ void residual_product(
        const uint4* w,const unsigned* ws,const uint4* x,const uint2* xs,
        const float* mult,Out* y,int n,int k,const int* order=nullptr){
    int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4,t=lane%4;
    int group=(blockIdx.x*(blockDim.x/32)+warp)/S,nk=k/64;
    float c[2][8]={};
    // Stream one-use weights and scales while reusing both activation tiles.
    #pragma unroll 4
    for(int i=warp%S;i<nk;i+=S){
        int tile=group*nk+i;
        auto a=__ldcs(w+tile*32+lane);
        unsigned sa=__ldcs(ws+tile*16+g*2+(t&1));
        #pragma unroll
        for(int b=0;b<2;b++){
            auto u=x[(b*nk+i)*32+lane];
            auto s=xs[(b*nk+i)*8+g];
            block4(c[b],a,u.x,u.y,sa,s.x);
            block4(c[b]+4,a,u.z,u.w,sa,s.y);
        }
    }
    #pragma unroll
    for(int i=0;i<8;i++) c[0][i]=(c[0][i]+c[1][i]*0.125f)*0.125f;
    if constexpr(S>1){
        __shared__ float buf[8][256];
        for(int i=0;i<8;i++) buf[i][threadIdx.x]=c[0][i];
        __syncthreads();
        if(warp%S) return;
        for(int i=0;i<8;i++) for(int u=1;u<S;u++) c[0][i]+=buf[i][threadIdx.x+32*u];
    }
    #pragma unroll
    for(int i=0;i<8;i++){
        int r=2*t+(i&1)+(i/4)*8, j=group*16+g+(i&2)*4;
        float value=c[0][i]*mult[j];
        if constexpr(sizeof(Out)==4) y[r*n+(order ? order[j] : j)]=value;
        else y[r*n+j]=rb(value);
    }
}
#define RESIDUAL4(S) extern "C" __global__ void residual4_##S(const uint4* w,const unsigned* ws,const uint4* x,const uint2* xs,const float* a,u16* y,int n,int k){residual_product<S>(w,ws,x,xs,a,y,n,k);}
RESIDUAL4(1)
RESIDUAL4(4)

// Preserve FP32 scores for the assistant shortlist and conditional selector.
extern "C" __global__ void draft_logits(const uint4* w,const unsigned* ws,const uint4* x,
                                      const uint2* xs,const float* a,float* y,int n,int k,const int* order){
    residual_product<1>(w,ws,x,xs,a,y,n,k,order);
}


// Parallelize K when an output projection is too narrow to fill the GPU.
template<int S> __device__ __forceinline__ void split4(const uint4* w,const unsigned* ws,const uint4* x,const uint2* xs,const float* alpha,u16* out,int rows,int n,int k) {
    int warp=threadIdx.x/32, lane=threadIdx.x%32, g=lane/4,t=lane%4;
    int group=(blockIdx.x*blockDim.x/32+warp)/S,nk=k/64;
    // Preserve the four K partitions and their reduction order.
    float c[8]={};
    #pragma unroll 4
    for(int i=warp%S;i<nk;i+=S){
        int tile=group*nk+i;
        auto a=__ldcs(w+tile*32+lane), b=x[i*32+lane];
        unsigned sa=__ldcs(ws+tile*16+g*2+(t&1));
        auto sb=xs[i*8+g];
        block4(c,a,b.x,b.y,sa,sb.x);
        block4(c+4,a,b.z,b.w,sa,sb.y);
    }
    __shared__ float buf[8][256];
    #pragma unroll
    for(int j=0;j<8;j++) buf[j][threadIdx.x]=c[j];
    __syncthreads();
    if(warp%S) return;
    #pragma unroll
    for(int i=0;i<8;i++){
        int r=2*t+(i&1)+(i/4)*8, j=group*16+g+(i&2)*4;
        for(int u=1;u<S;u++) c[i]+=buf[i][threadIdx.x+32*u];
        if(r<rows) out[r*n+j]=rb(c[i]*alpha[j]);
    }
}
#define SPLIT4(N,S) extern "C" __global__ void tile4_##N##_16(const uint4* w,const unsigned* ws,const uint4* x,const uint2* xs,const float* a,u16* y,int rows,int n,int k){split4<S>(w,ws,x,xs,a,y,rows,n,k);}
SPLIT4(16,4)

__device__ __forceinline__ unsigned nativepair(unsigned v,float scale) {
    float a,b;
    asm("{ .reg .b8 x,y,z,t; .reg .b32 h; .reg .f16 l,r; mov.b32 {x,y,z,t}, %2; "
        "cvt.rn.f16x2.e2m1x2 h,x; mov.b32 {l,r},h; cvt.f32.f16 %0,l; cvt.f32.f16 %1,r; }"
        :"=f"(a),"=f"(b):"r"(v));
    unsigned both;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(both):"f"(b*scale),"f"(a*scale));
    return both;
}

template<int S,int B,bool Head=false,int Unroll=2>
__device__ __forceinline__ void tiles16(const uint2* w, const unsigned* ws,
                                    const float* mult, const unsigned* x, u16* out,
                                    int rows, int n, int k) {
    int lane=threadIdx.x%32, warp=threadIdx.x/32;
    int group=(blockIdx.x*blockDim.x/32+warp)/S;
    int g=lane/4,t=lane%4, nk=k/64;
    int col=group*8+g, base=blockIdx.y*16*B;
    float c[B][4]={};
    float alpha=mult[col];
    #pragma unroll Unroll
    for(int i=warp%S;i<nk;i+=S) {
        int tile=group*nk+i;
        uint2 data=w[tile*32+lane];
        unsigned scale=ws[tile*8+g];
        #pragma unroll
        for(int j=0;j<4;j++) {
            float s=e4(scale>>(8*j))*alpha;
            unsigned b0=nativepair(data.x>>(8*j),s), b1=nativepair(data.y>>(8*j),s);
            #pragma unroll
            for(int l=0;l<B;l++){
                auto p=((const uint4*)x)[(min(int(blockIdx.y)*B+l,(rows-1)/16)*nk*4+4*i+j)*32+lane];
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                    : "+f"(c[l][0]), "+f"(c[l][1]), "+f"(c[l][2]), "+f"(c[l][3])
                    : "r"(p.x), "r"(p.y), "r"(p.z), "r"(p.w), "r"(b0), "r"(b1));
            }
        }
    }
    if constexpr(S>1) {
        __shared__ float buf[4][256];
        for(int j=0;j<4;j++) buf[j][threadIdx.x]=c[0][j];
        __syncthreads();
        if(warp%S) return;
        for(int i=0;i<4;i++) for(int u=1;u<S;u++) c[0][i]+=buf[i][threadIdx.x+32*u];
    }
    for(int l=0;l<B;l++) {
        int r=base+16*l+g,b=group*8+2*t;
        if constexpr(Head) {
            float* scores=(float*)out;
            if (r<rows) {scores[r*n+b]=c[l][0];scores[r*n+b+1]=c[l][1];}
            if (r+8<rows){scores[(r+8)*n+b]=c[l][2];scores[(r+8)*n+b+1]=c[l][3];}
            continue;
        }
        if (r<rows) {out[r*n+b]=rb(c[l][0]);out[r*n+b+1]=rb(c[l][1]);}
        if (r+8<rows){out[(r+8)*n+b]=rb(c[l][2]);out[(r+8)*n+b+1]=rb(c[l][3]);}
    }
}
#define TILE16(N,M) extern "C" __global__ void tile16_##N##_##M(const uint2* w,const unsigned* ws,const float* a,const unsigned* x,u16* y,int rows,int n,int k){tiles16<32/N,M/16>(w,ws,a,x,y,rows,n,k);}
extern "C" __global__ void score16(const uint2* w,const unsigned* ws,const float* a,const unsigned* x,u16* y,int rows,int n,int k){tiles16<2,1,true,8>(w,ws,a,x,y,rows,n,k);}
extern "C" __global__ void output16(const uint2* w,const unsigned* ws,const float* a,const unsigned* x,u16* y,int rows,int n,int k){tiles16<4,1,false,1>(w,ws,a,x,y,rows,n,k);}
TILE16(16,16)
TILE16(8,16)
TILE16(32,64)

// Construct a single 16-row gather for the draft feature projection.
// Duplicate only the last valid row inside this lane. commit_kv checks
// the individual counts, so padding never enters any persistent ring.
extern "C" __global__ void pack_accept_path(const int* path, int* packed, int offset) {
    int i=threadIdx.x;
    packed[offset+i]=offset+path[min(i,path[16]-1)];
    if(!offset && !i) packed[16]=16;
}

// Fuse accepted feature selection with the assistant FC input packing.
extern "C" __global__ void gather_taps(const unsigned* x, uint4* out, const int* path) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=idx/32, g=idx/4%8, t=idx%4;
    int last=path[16]-1;
    auto a=x+path[min(g,last)]*16640+tile*8+t;
    auto b=x+path[min(g+8,last)]*16640+tile*8+t;
    out[idx]=make_uint4(a[0],b[0],a[4],b[4]);
}

extern "C" __global__ void interleave16(const unsigned* x, uint4* out, int rows, int k) {
    int idx=blockIdx.x*blockDim.x+threadIdx.x;
    int tile=idx/32, g=idx/4%8, t=idx%4;
    int r=tile/(k/16)*16+g, i=tile%(k/16);
    auto a=x+min(r,rows-1)*(k/2)+i*8+t;
    auto b=x+min(r+8,rows-1)*(k/2)+i*8+t;
    out[idx]=make_uint4(a[0],b[0],a[4],b[4]);
}

// A warp streams 16 queries through disjoint stripes of the context.
// Softmax statistics and the partial output stay in FP32 until the merge.
__device__ __forceinline__ unsigned bf2(float a,float b) {
    unsigned both;
    asm("cvt.rn.bf16x2.f32 %0,%1,%2;":"=r"(both):"f"(b),"f"(a));
    return both;
}
__device__ __forceinline__ void mac16(float *c,uint4 a,uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a.x),"r"(a.y),"r"(a.z),"r"(a.w),"r"(b.x),"r"(b.y));
}
// Grouped decode packs the 16 query heads of one KV group together.
// Each tree node sees exactly the same logical key order as standalone
// greedy decoding, even when several siblings share a rotary position.
template<bool Local, bool Draft, bool Grouped=false, bool Share=false, bool Sparse=false>
__device__ __forceinline__ void stripes(const unsigned* q,const u8* kv,float* tmp,
                                    const int* start,int cap,int rows,int splits,
                                    const int* tree=nullptr,const int* keep=nullptr,int row_base=0) {
    int lane=threadIdx.x%32, g=lane/4,t=lane%4;
    int h=blockIdx.x, r0=blockIdx.y*16, part=blockIdx.z*4+threadIdx.x/32;
    if constexpr(Draft) r0-=row_base;
    int beg=*start+r0, end=min(*start+rows,beg+16);
    if constexpr(Grouped) {
        r0=(Share ? blockIdx.y*4+threadIdx.x/32 : blockIdx.y) - row_base;
        if constexpr(Share) part=blockIdx.z;
        h*=16;
        beg=*start+(tree ? tree[r0] : r0);
        end=beg+1;
    }
    int first=Local ? max(0,beg-2047) : 0;
    int qr=min(r0+g,rows-1),qs=min(r0+g+8,rows-1);
    uint4 query[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        auto p=q+h*64+i*8+t;
        if constexpr(Grouped) {
            p+=r0*2048+g*64;
            query[i]=make_uint4(p[0],p[512],p[4],p[516]);
        } else query[i]=make_uint4(p[qr*2048],p[qs*2048],p[qr*2048+4],p[qs*2048+4]);
    }
    __shared__ __align__(16) unsigned sh[4][16][72];
    __shared__ __align__(16) unsigned common[Share?2:1][Share?16:1][Share?72:1];
    auto sm=sh[threadIdx.x/32];
    float acc[16][4]={}, high[2]={-1.e30f,-1.e30f}, denom[2]={};
    int sp_kept = Sparse ? keep[blockIdx.x * 256] : -1;
    int sp_on = Sparse && sp_kept >= 0;
    int sp_keep_tiles = sp_on ? sp_kept * 4 : 0;
    int sp_tail_tile = sp_on ? ((*start >> 6) * 4) : 0;
    int sp_end_tiles = (end + 15) >> 4;
    int sp_tail_tiles = sp_on ? max(0, sp_end_tiles - sp_tail_tile) : 0;
    int sp_total = sp_on ? (sp_keep_tiles + sp_tail_tiles) : 0;
    int loop_beg = sp_on ? part : (first / 16 + part);
    int loop_end = sp_on ? sp_total : sp_end_tiles;
    int loop_step = splits;
    for(int ti=loop_beg; ti<loop_end; ti+=loop_step) {
        int base = sp_on
            ? (ti < sp_keep_tiles
                ? ((keep[blockIdx.x * 256 + 1 + (ti >> 2)] << 6) | ((ti & 3) << 4))
                : ((sp_tail_tile + (ti - sp_keep_tiles)) << 4))
            : (ti << 4);
        if(base >= end) continue;
        float score[2][4]={};
        // Only full tiles before the root are common to all four rows.
        // Their iteration counts are identical even for different tree depths.
        bool shared_tile=Share && base+16<=*start;
        if constexpr(Share) {
            if(shared_tile){
                __syncthreads();
                int next_ti=ti+loop_step;
                int next=-1;
                if(next_ti<loop_end){
                    next = sp_on
                        ? (next_ti < sp_keep_tiles
                            ? ((keep[blockIdx.x * 256 + 1 + (next_ti >> 2)] << 6) | ((next_ti & 3) << 4))
                            : ((sp_tail_tile + (next_ti - sp_keep_tiles)) << 4))
                        : (next_ti << 4);
                }
                if(next>=0 && next+16<=*start && threadIdx.x<80){
                    int tid=threadIdx.x;
                    const u8* address=tid<64 ? kv+(next+tid/4)*256+h*4+(tid%2)*32+(tid%4)/2*128
                                            : kv+cap*256+(next+tid-64)*32;
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(address));
                }
                #pragma unroll
                for(int half=0;half<2;half++){
                    int row=half*8+g;
                    #pragma unroll
                    for(int j=threadIdx.x/32;j<8;j+=4){
                        int off=((base+row)*4+h/16)*128+j*16+2*t;
                        auto scales=kv+cap*256;
                        #pragma unroll
                        for(int p=0;p<2;p++){
                            int elem=off+p*256;
                            float s=e4(scales[elem/16]);
                            auto a=kv+elem/2;
                            common[p][row][j*8+t]=nativepair(a[0],s);
                            common[p][row][j*8+t+4]=nativepair(a[4],s);
                        }
                    }
                }
                __syncthreads();
            }
        }
        #pragma unroll
        for(int half=0;half<2;half++){
            int pos=base+half*8+g;
            int slot=min(pos,end-1);
            if constexpr(Grouped) {
                if(tree && slot>=*start) slot=*start+tree[16+r0*16+slot-*start];
            }
            if constexpr(Local) slot=cap==4096 ? (slot&4095) : slot%cap;
            int off=(slot*(Draft?16:4)+(Draft?h/4:h/16))*128;
            int voff=off+(Draft?1024:256);
            #pragma unroll
            for(int j=0;j<8;j++){
                int k=j*16+2*t;
                uint2 b,v;
                if constexpr(Local) {
                    auto a=(const unsigned*)kv;
                    int i=(off+k)/2,u=(voff+k)/2;
                    b=make_uint2(a[i],a[i+4]);
                    v=make_uint2(a[u],a[u+4]);
                } else if(shared_tile){
                    auto a=common[0][half*8+g]+j*8+t;
                    auto d=common[1][half*8+g]+j*8+t;
                    b=make_uint2(a[0],a[4]);
                    v=make_uint2(d[0],d[4]);
                } else {
                    auto scales=kv+cap*256;
                    float sk=e4(scales[(off+k)/16]),sv=e4(scales[(voff+k)/16]);
                    auto a=kv+(off+k)/2,d=kv+(voff+k)/2;
                    b=make_uint2(nativepair(a[0],sk),nativepair(a[4],sk));
                    v=make_uint2(nativepair(d[0],sv),nativepair(d[4],sv));
                }
                mac16(score[half],query[j],b);
                sm[half*8+g][j*8+t]=v.x;
                sm[half*8+g][j*8+t+4]=v.y;
            }
        }
        __syncwarp();
        unsigned weights[4];
        #pragma unroll
        for(int a=0;a<2;a++){
            int pos=Grouped ? beg : beg+g+8*a;
            float m=high[a];
            #pragma unroll
            for(int b=0;b<2;b++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    int key=base+b*8+2*t+j;
                    bool ok=(Draft ? key<end : key<=pos) && (!Local || key>=pos-2047);
                    float v=ok ? score[b][a*2+j]*0.08838834764831845f : -1.e30f;
                    score[b][a*2+j]=v;
                    m=fmaxf(m,v);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
            float old=__expf(high[a]-m);
            high[a]=m;
            denom[a]*=old;
            #pragma unroll
            for(int b=0;b<2;b++){
                float u=score[b][a*2],v=score[b][a*2+1];
                float x=u==-1.e30f ? 0.f : __expf(u-m);
                float y=v==-1.e30f ? 0.f : __expf(v-m);
                weights[2*b+a]=bf2(x,y);
                denom[a]+=x+y;
            }
            #pragma unroll
            for(int j=0;j<16;j++){
                acc[j][2*a]*=old;
                acc[j][2*a+1]*=old;
            }
        }
        uint4 probs=make_uint4(weights[0],weights[1],weights[2],weights[3]);
        #pragma unroll
        for(int j=0;j<16;j++){
            uint2 v;
            unsigned addr=(unsigned)__cvta_generic_to_shared(&sm[lane%16][j*4]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                :"=r"(v.x),"=r"(v.y):"r"(addr));
            mac16(acc[j],probs,v);
        }
        __syncwarp();
    }
    #pragma unroll
    for(int a=0;a<2;a++){
        int row=r0+g+8*a;
        float d=denom[a];
        d+=__shfl_xor_sync(0xffffffff,d,1);
        d+=__shfl_xor_sync(0xffffffff,d,2);
        if(Grouped || row<rows){
            int idx=Grouped ? r0*32+h+g+8*a : row*32+h;
            float* dest=tmp+(idx*splits+part)*132;
            if(!t){dest[128]=high[a];dest[129]=d;}
            #pragma unroll
            for(int i=0;i<16;i++){
                dest[i*8+2*t]=acc[i][a*2];
                dest[i*8+2*t+1]=acc[i][a*2+1];
            }
        }
    }
}
#define STRIPES(NAME,L,D) extern "C" __global__ void NAME(const unsigned* q,const u8* kv,float* tmp,const int* start,int cap,int rows,int splits){stripes<L,D>(q,kv,tmp,start,cap,rows,splits);}
STRIPES(local16,true,false)
STRIPES(global16,false,false)
STRIPES(draft16,true,true)
extern "C" __global__ void draft16_lanes(const unsigned* q, float* tmp,
        const __grid_constant__ DraftLanes lanes) {
    int k=blockIdx.y, base=lanes.base[k];
    if (k*4!=base) return;
    stripes<true,true>(q+base*2048,(const u8*)lanes.kv[k],tmp+base*32*16*132,
        lanes.start[k],lanes.cap[k],lanes.width[k],16,nullptr,nullptr,k*16);
}
#define GROUPED(NAME,L) extern "C" __global__ void NAME(const unsigned* q,const u8* kv,float* tmp,const int* start,int cap,int rows,int splits,const int* tree){stripes<L,false,true>(q,kv,tmp,start,cap,rows,splits,tree);}
GROUPED(grouped_local,true)
GROUPED(grouped_global,false)
// The warp reduction, KV representation and physical lane ring never
// change. Only the launch grid and the offsets in the shared scratch do.
template<bool Local, bool Share>
__device__ __forceinline__ void lane_stripes(const unsigned* q, float* tmp,
        int splits, const DecodeLanes& lanes) {
    int k=Share ? blockIdx.y : blockIdx.y/4;
    int base=lanes.base[k];
    auto start=lanes.start[k];
    stripes<Local,false,true,Share>(q+base*2048,lanes.kv[k],tmp+base*32*splits*132,
        start,lanes.cap[k],16-base,splits,start+17,nullptr,base);
}
#define LANE_ATTN(NAME,L,S) extern "C" __global__ void NAME(const unsigned* q,float* tmp,int splits,const __grid_constant__ DecodeLanes lanes){lane_stripes<L,S>(q,tmp,splits,lanes);}
LANE_ATTN(lanes_local,true,false)
LANE_ATTN(lanes_global,false,false)
LANE_ATTN(lanes_shared,false,true)
#undef LANE_ATTN
extern "C" __global__ void shared_global(const unsigned* q,const u8* kv,float* tmp,
        const int* start,int cap,int rows,int splits,const int* tree){
    stripes<false,false,true,true>(q,kv,tmp,start,cap,rows,splits,tree);
}
extern "C" __global__ void sparse_global(const unsigned* q,const u8* kv,float* tmp,
        const int* start,int cap,int rows,int splits,const int* tree,const int* keep){
    stripes<false,false,true,true,true>(q,kv,tmp,start,cap,rows,splits,tree,keep);
}

// Compute per-64-token block exact center/radius bounds for global NoPE K vectors.
// bounds layout: [blk][kvh (2)][center(128) | radius(128)] in BF16 (1024 B/block).
extern "C" __global__ void update_global_bounds(const u8* kv, u16* bounds, int cap,
        int blk_lo, int blk_hi) {
    int kvh = blockIdx.x;
    int blk = blk_lo + blockIdx.y;
    if (blk >= blk_hi) return;
    int d = threadIdx.x;
    int b_off = blk * 64;
    const u8* scales = kv + cap * 256;
    float lo = 1.e30f, hi = -1.e30f;
    #pragma unroll 4
    for (int t = 0; t < 64; t++) {
        int slot = b_off + t;
        int elem = (slot * 4 + kvh) * 128 + d;
        float s = e4(scales[elem >> 4]);
        u8 byte = kv[elem >> 1];
        float v = bf(rb(e2(byte >> ((elem & 1) * 4)) * s));
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    int dst = ((blk * 2 + kvh) * 2) * 128 + d;
    bounds[dst] = rb(0.5f * (lo + hi));
    bounds[dst + 128] = rb(0.5f * (hi - lo));
}

// Pass 1 of DS_SM86-style parallel exact-bound block screening:
// 16 splits per KV head (32 CTAs total), 16 warps per CTA (1 warp per query head).
// Zero __syncthreads() inside the scan loop; bounds broadcast from L1/L2 cache.
extern "C" __global__ void screen_global_part(const u16* q, const u16* bounds,
        unsigned* tmp, const int* start, int k_mid, int rad_milli) {
    constexpr int SINK = 4;
    constexpr int TAIL = 32;
    int kvh = blockIdx.x;
    int split = blockIdx.y;
    int committed = *start;
    int n_blks = committed >> 6;
    if (k_mid <= 0 || n_blks < SINK + TAIL + k_mid + 32 || n_blks > 4096) return;

    float rad_alpha = rad_milli * 0.001f;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = kvh * 16 + warp;
    const uint2* qptr = (const uint2*)(q + qh * 128);
    uint2 qp = qptr[lane];
    u16 qraw[4] = {u16(qp.x), u16(qp.x >> 16), u16(qp.y), u16(qp.y >> 16)};
    float qv[4], aqv[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        qv[i] = bf(qraw[i]);
        aqv[i] = fabsf(qv[i]) * rad_alpha;
    }

    float ls[16];
    int lb[16];
    #pragma unroll
    for (int i = 0; i < 16; i++) { ls[i] = -1.e30f; lb[i] = -1; }
    float min_v = -1.e30f;
    int min_p = 0;
    int mid_end = n_blks - TAIL;

    for (int b = SINK + split; b < mid_end; b += 16) {
        const uint2* bptr = (const uint2*)(bounds + ((b * 2 + kvh) * 2) * 128);
        uint2 cp = bptr[lane];
        uint2 rp = bptr[lane + 32];
        float sc = 0.f;
        sc += qv[0] * bf(u16(cp.x))       + aqv[0] * bf(u16(rp.x));
        sc += qv[1] * bf(u16(cp.x >> 16)) + aqv[1] * bf(u16(rp.x >> 16));
        sc += qv[2] * bf(u16(cp.y))       + aqv[2] * bf(u16(rp.y));
        sc += qv[3] * bf(u16(cp.y >> 16)) + aqv[3] * bf(u16(rp.y >> 16));
        sc = sum32(sc);
        if (lane == 0 && sc > min_v) {
            ls[min_p] = sc;
            lb[min_p] = b;
            min_v = ls[0];
            min_p = 0;
            #pragma unroll
            for (int i = 1; i < 16; i++) {
                if (ls[i] < min_v) { min_v = ls[i]; min_p = i; }
            }
        }
    }
    if (lane == 0) {
        float* part_s = (float*)tmp;
        int* part_b = (int*)(tmp + 8192);
        int base = (qh * 16 + split) * 16;
        #pragma unroll
        for (int i = 0; i < 16; i++) {
            part_s[base + i] = ls[i];
            part_b[base + i] = lb[i];
        }
    }
}

// Pass 2: each warp reduces 256 candidates (16 splits x 16) to exact Top-16 for its head,
// then thread 0 builds the fair round-robin + +-1 neighbor bitset (Sink 4 + k_mid + Tail 32).
extern "C" __global__ void screen_global_merge(const unsigned* tmp, int* keep,
        const int* start, int k_mid) {
    constexpr int SINK = 4;
    constexpr int TAIL = 32;
    int kvh = blockIdx.x;
    int committed = *start;
    int n_blks = committed >> 6;
    int* out = keep + kvh * 256;
    if (k_mid <= 0 || n_blks < SINK + TAIL + k_mid + 32 || n_blks > 4096) {
        if (threadIdx.x == 0) out[0] = -1;
        return;
    }
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int qh = kvh * 16 + warp;
    const float* part_s = (const float*)tmp + qh * 256;
    const int* part_b = (const int*)(tmp + 8192) + qh * 256;

    float vs[8];
    int vb[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) {
        int idx = lane + i * 32;
        vs[i] = part_s[idx];
        vb[i] = part_b[idx];
    }
    __shared__ int top_b[16][16];
    for (int r = 0; r < 16; r++) {
        float best_s = vs[0];
        int best_slot = 0;
        #pragma unroll
        for (int i = 1; i < 8; i++) {
            if (vs[i] > best_s) { best_s = vs[i]; best_slot = i; }
        }
        int best_lane = lane;
        int best_blk = vb[best_slot];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ps = __shfl_xor_sync(0xffffffffu, best_s, off);
            int pl = __shfl_xor_sync(0xffffffffu, best_lane, off);
            int pb = __shfl_xor_sync(0xffffffffu, best_blk, off);
            if (ps > best_s || (ps == best_s && pl < best_lane)) {
                best_s = ps; best_lane = pl; best_blk = pb;
            }
        }
        if (lane == 0) top_b[warp][r] = (best_s > -1.e29f) ? best_blk : -1;
        if (lane == best_lane) vs[best_slot] = -1.e30f;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int mid_end = n_blks - TAIL;
        unsigned sel[128];
        int words = (n_blks + 31) >> 5;
        for (int i = 0; i < words; i++) sel[i] = 0u;
        auto mark = [&](int blk) {
            if (blk >= 0 && blk < n_blks) {
                unsigned bit = 1u << (blk & 31);
                if (!(sel[blk >> 5] & bit)) {
                    sel[blk >> 5] |= bit;
                    return 1;
                }
            }
            return 0;
        };
        for (int b = 0; b < SINK; b++) mark(b);
        for (int b = mid_end; b < n_blks; b++) mark(b);
        int mid_added = 0;
        int cap_mid = k_mid > (255 - SINK - TAIL) ? (255 - SINK - TAIL) : k_mid;
        for (int r = 0; r < 16 && mid_added < cap_mid; r++) {
            for (int h = 0; h < 16 && mid_added < cap_mid; h++) {
                int b = top_b[h][r];
                if (b < SINK || b >= mid_end) continue;
                mid_added += mark(b);
                if (r <= 1 && mid_added < cap_mid) {
                    if (b - 1 >= SINK) mid_added += mark(b - 1);
                    if (mid_added < cap_mid && b + 1 < mid_end) mid_added += mark(b + 1);
                }
            }
        }
        int count = 0;
        for (int b = 0; b < n_blks && count < 255; b++) {
            if (sel[b >> 5] & (1u << (b & 31))) {
                out[1 + count] = b;
                count++;
            }
        }
        out[0] = count;
    }
}

template<int S>
__device__ __forceinline__ void merge_stripes(const float* tmp,const u16* z,u16* out,
                                             int count,const float* gains) {
    int splits=S ? S : count;
    int idx=blockIdx.x,d=threadIdx.x;
    auto p=tmp+idx*splits*132;
    float m=-1.e30f;
    for(int i=0;i<splits;i++) m=fmaxf(m,p[i*132+128]);
    float sum=0,y=0;
    for(int i=0;i<splits;i++){
        float f=__expf(p[i*132+128]-m);
        sum+=p[i*132+129]*f;
        y+=p[i*132+d]*f;
    }
    float gate=z ? 1.f/(1.f+__expf(-scaled(z[(idx/32)*8704+4608+(idx%32)*128+d],gains,idx/32))) : 1.f;
    out[idx*128+d]=rb(y/sum*gate);
}

extern "C" __global__ void merge16(const float* tmp,const u16* z,u16* out,int splits,
                                  const float* gains) {
    if(splits==20) merge_stripes<20>(tmp,z,out,splits,gains);
    else if(splits==16) merge_stripes<16>(tmp,z,out,splits,gains);
    else if(splits==4) merge_stripes<4>(tmp,z,out,splits,gains);
    else merge_stripes<0>(tmp,z,out,splits,gains);
}

// One expansion per global layer, shared by all 32 heads and all tree
// nodes. E2M1 * E4M3 fits exactly in BF16. Keep persistent storage FP4.
extern "C" __global__ void expand_kv(const u8* kv, uint4* dst,
                                     const int* start, int cap, int rows) {
    int end = (*start + rows) * 64;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < end;
         i += gridDim.x * blockDim.x) {
        unsigned data = ((const unsigned*)kv)[i];
        float s = e4(kv[cap*256+i/2]);
        // Place the first eight values from each FP4 block together so
        // the eight lanes can issue two contiguous 128-byte reads per head.
        int j = (i & ~15) + (i & 1)*8 + ((i >> 1) & 7);
        dst[j] = make_uint4(nativepair(data,s), nativepair(data>>8,s),
                            nativepair(data>>16,s), nativepair(data>>24,s));
    }
}

// Decode one query per CTA. Eight lanes share one key and each group
// follows a fixed logical sequence, independent of speculative siblings.
template<bool Local, bool Expanded>
__device__ __forceinline__ void reduce_keys(const u16* q,const u8* kv,const u16* z,
                                           u16* out,const int* start,int cap,const int* tree) {
    int r=blockIdx.y,h=blockIdx.x, d=threadIdx.x%8, stripe=threadIdx.x/8;
    int pos=*start+(tree?tree[r]:r), lo=Local?max(0,pos-2047):0;
    int idx=r*4096+h*128+16*d;
    float query[16],v[16]={},hi=-1.e30f,den=0;
    #pragma unroll
    for(int j=0;j<16;j++) query[j]=bf(q[idx+j]);
    constexpr int Unroll = Expanded ? 1 : 2;
    #pragma unroll Unroll
    for(int p=lo+stripe;p<=pos;p+=16){
        int s=tree && p>=*start ? *start+tree[16+r*16+p-*start] : p;
        if constexpr(Local) s=cap==4096?(s&4095):s%cap;
        int off=32*s+8*(h/16)+d;
        float score=0, value[16];
        if constexpr(Local || Expanded) {
            constexpr int stride = Expanded ? 8 : 1;
            int base = Expanded ? 64*s+16*(h/16)+d : 2*off;
            auto ptr=((const uint4*)kv)+base;
            uint4 key[2]={ptr[0],ptr[stride]},val[2]={ptr[32],ptr[32+stride]};
            #pragma unroll
            for(int j=0;j<16;j++) {
                score+=query[j]*bf(((u16*)key)[j]);
                value[j]=bf(((u16*)val)[j]);
            }
        }else{
            auto a=(const u64*)kv;
            u64 key=a[off],val=a[off+16];
            float sk=e4(kv[cap*256+off]),sv=e4(kv[cap*256+off+16]);
            #pragma unroll
            for(int j=0;j<16;j++){
                score+=query[j]*(e2(key>>(4*j))*sk);
                value[j]=e2(val>>(4*j))*sv;
            }
        }
        #pragma unroll
        for(int i=4;i;i>>=1) score+=__shfl_xor_sync(0xffu<<((threadIdx.x%32)&24),score,i,8);
        score*=0.08838834764831845f;
        float m=fmaxf(hi,score);
        float old=__expf(hi-m),prob=__expf(score-m);
        hi=m;
        den=den*old+prob;
        #pragma unroll
        for(int j=0;j<16;j++) v[j]=v[j]*old+value[j]*prob;
    }
    __shared__ float high[16],norm[16],data[16][130];
    if(!d){high[stripe]=hi;norm[stripe]=den;}
    #pragma unroll
    for(int i=0;i<16;i++) data[i][threadIdx.x]=v[i];
    __syncthreads();
    int ch=threadIdx.x%16, lane=threadIdx.x/16;
    float m=high[0];
    #pragma unroll
    for(int j=1;j<16;j++) m=fmaxf(m,high[j]);
    float y=0,w=0;
    #pragma unroll
    for(int j=0;j<16;j++) {
        float f=__expf(high[j]-m);
        y+=f*data[ch][j*8+lane];
        w+=f*norm[j];
    }
    int offset=h*128+threadIdx.x;
    float gate=1.f/(1.f+__expf(-bf(z[r*8704+4608+offset])));
    out[r*4096+offset]=rb(y/w*gate);
}
#define REDUCE_KEYS(NAME,L,E) extern "C" __global__ void NAME(const u16* q,const u8* kv,const u16* z,u16* out,const int* start,int cap,const int* tree){reduce_keys<L,E>(q,kv,z,out,start,cap,tree);}
REDUCE_KEYS(local_keys,true,false)
REDUCE_KEYS(global_keys,false,false)
REDUCE_KEYS(expanded_keys,false,true)

// Reconstruct the original row-major FP4 codes for cuBLASLt without
// changing the decode layout or keeping a second copy of the weights.
extern "C" __global__ void restore4(const uint4* w, uint4* out,int k) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int tile=blockIdx.x*4+warp, nk=k/64;
    auto v=w[tile*32+lane];
    __shared__ unsigned sh[4][16][9];
    auto p=sh[warp];
    int g=lane/4, t=lane%4;
    p[g][t]=v.x;p[g+8][t]=v.y;p[g][t+4]=v.z;p[g+8][t+4]=v.w;
    // Four adjacent 64-column tiles form one 128-byte output segment.
    // D, FF and the attention output width are all multiples of 256.
    __syncthreads();
    int r=threadIdx.x/8, sub=lane%8;
    auto row=sh[sub/2][r]+(sub%2)*4;
    int first=blockIdx.x*4;
    out[((first/nk*16+r)*nk+first%nk)*2+sub]=make_uint4(row[0],row[1],row[2],row[3]);
}
extern "C" __global__ void restore16(const uint2* w, uint4* out,int k) {
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    int tile=blockIdx.x*4+warp, nk=k/64;
    __shared__ unsigned sh[4][16][9];
    auto p=sh[warp];
    int g=lane/4,t=lane%4;
    #pragma unroll
    for(int h=0;h<2;h++){
        auto v=w[(tile+(tile/nk+h)*nk)*32+lane];
        #pragma unroll
        for(int j=0;j<2;j++){
            unsigned a=j?v.y:v.x;
            unsigned b=__shfl_xor_sync(0xffffffff,a,1);
            unsigned c=__shfl_xor_sync(0xffffffff,a,2);
            unsigned d=__shfl_xor_sync(0xffffffff,a,3);
            unsigned lo=__byte_perm(a,b,0x4040+0x1111*t);
            unsigned hi=__byte_perm(c,d,0x4040+0x1111*t);
            unsigned idx=t==0?0x5410:t==1?0x4501:t==2?0x1054:0x0145;
            p[h*8+g][2*t+j]=__byte_perm(lo,hi,idx);
        }
    }
    // Four adjacent 64-column tiles form one 128-byte output segment.
    // D, FF and the attention output width are all multiples of 256.
    __syncthreads();
    int r=threadIdx.x/8, sub=lane%8;
    auto row=sh[sub/2][r]+(sub%2)*4;
    int first=blockIdx.x*4;
    out[((first/nk*16+r)*nk+first%nk)*2+sub]=make_uint4(row[0],row[1],row[2],row[3]);
}

// Dynamic row scale for the attention projections. Preserve the MLP's
// exported static activation scale on the other two projections.
extern "C" __global__ void row_scale(const u16* x,float* scales,int k){
    __shared__ float maxima[8];
    int t=threadIdx.x;
    float m=0;
    auto row=(const uint4*)(x+blockIdx.x*k);
    for(int j=t;j<k/8;j+=256){
        uint4 v=row[j];
        #pragma unroll
        for(int a=0;a<8;a++) m=fmaxf(m,fabsf(bf(((u16*)&v)[a])));
    }
    for(int j=16;j;j>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
    if(!(t%32)) maxima[t/32]=m;
    __syncthreads();
    if(t<32){
        m=t<8?maxima[t]:0.f;
        for(int j=16;j;j>>=1)m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,j));
        if(!t) scales[blockIdx.x]=fmaxf(m*(1.f/2688.f),1.e-12f);
    }
}

template<bool Decode>
__device__ __forceinline__ void encode_mlp(const uint4* x,u64* codes,u8* scales,const float* global,
                                           int rows,int k,int per_row){
    int i=blockIdx.x*blockDim.x+threadIdx.x,groups=k/16;
    int r=i/groups, j=i%groups;
    int at=(r/128*(groups/4)+j/4)*512+r%32*16+(r%128)/32*4+j%4;
    int tile=0;
    if constexpr(Decode){
        // Write the two B operands and their scales directly in MMA order.
        // Pad the last tile with its final real row, just like interleave4.
        if(r>=((rows+15)&~15)) return;
        tile=r/16*(groups/4)+j/4;
        at=tile*64+(r%8)*8+(r%16)/8*4+j%4;
        i=min(r,rows-1)*groups+j;
    } else if(r>=rows){scales[at]=0;codes[i]=0;return;}
    int srcrow=min(r,rows-1);
    float a=global[per_row==1?r:0];
    int start=per_row==2 ? (i+srcrow*groups)*2:i*2;
    uint4 data[2]={x[start],x[start+1]};
    uint4 up[2];
    if(per_row==2) {
        up[0]=x[start+groups*2];up[1]=x[start+groups*2+1];
    }
    float val[16],m=0;
    #pragma unroll
    for(int t=0;t<16;t++){
        val[t]=bf(((u16*)data)[t]);
        if(per_row==2){
            float v=val[t];
            val[t]=bf(rb(v*bf(((u16*)up)[t])/(1.f+__expf(-v))));
        }
        m=fmaxf(m,fabsf(val[t]));
    }
    u8 s=fp8(fmaxf(m/(6.f*a),1.f/512));
    scales[at]=s;
    float d=e4(s)*a;
    u64 packed=0;
    #pragma unroll
    for(int t=0;t<8;t++) packed|=u64(fp4(val[2*t]/d,val[2*t+1]/d))<<(8*t);
    if constexpr(Decode){
        int pos=tile*128+(r%8)*16+(j%2)*8+(r%16)/8*2+j%4/2;
        ((unsigned*)codes)[pos]=unsigned(packed);
        ((unsigned*)codes)[pos+4]=unsigned(packed>>32);
    } else codes[i]=packed;
}

extern "C" __global__ void encode_lt(const uint4* x,u64* codes,u8* scales,const float* global,
                                     int rows,int k,int per_row){
    encode_mlp<false>(x,codes,scales,global,rows,k,per_row);
}

extern "C" __global__ void encode_tile(const uint4* x,u64* codes,u8* scales,const float* global,
                                       int rows,int k,int gated){
    encode_mlp<true>(x,codes,scales,global,rows,k,gated ? 2 : 0);
}

// Transform each KV cell just once, shared by the sixteen query heads
// in its group. Each key and transposed value tile is in MMA lane order.
extern "C" __global__ void panel_kv(const u8* kv,uint4* panels,const int* start,
                                    int cap,int rows,int local) {
    int first=local ? max(0,(*start-2047)/16):0;
    int tile=blockIdx.x/2, head=blockIdx.x%2;
    int base=(first+tile)*16,end=*start+rows;
    if(base>=end) return;
    int th=threadIdx.x,lane=th%32,j=th/32,g=lane/4,t=lane%4;
    __shared__ unsigned sh[2][16][68];
    int r=th/16,u=th%16,pos=base+r;
    int slot=local ? pos%cap : pos;
    #pragma unroll
    for(int a=0;a<2;a++){
        int off=slot*512+head*128+256*a+u*8;
        uint4 v={};
        if(pos<end) {
            if(local) v=((const uint4*)kv)[off/8];
            else {
                unsigned data=((const unsigned*)kv)[off/8];
                float s=e4(kv[cap*256+off/16]);
                v=make_uint4(nativepair(data,s),nativepair(data>>8,s),
                             nativepair(data>>16,s),nativepair(data>>24,s));
            }
        }
        ((uint4*)sh[a][r])[u]=v;
    }
    __syncthreads();
    auto p=panels+blockIdx.x*512+th;
    int k=j*8+t;
    p[0]=make_uint4(sh[0][g][k],sh[0][g][k+4],sh[0][g+8][k],sh[0][g+8][k+4]);
    unsigned v[4];
    #pragma unroll
    for(int b=0;b<4;b++) {
        int col=j*8+(b/2)*4+g/2, row=t*2+(b%2)*8;
        v[b]=__byte_perm(sh[1][row][col],sh[1][row+1][col],(g%2)?0x7632:0x5410);
    }
    p[256]=make_uint4(v[0],v[1],v[2],v[3]);
}

extern "C" __global__ void panels16(const unsigned* q,const uint4* panels,u16* out,
                                    const int* start,int local,int rows,const u16* z,
                                    const float* gains) {
    int lane=threadIdx.x%32, g=lane/4,t=lane%4;
    int h=blockIdx.x*4+threadIdx.x/32, r0=(gridDim.y-1-blockIdx.y)*16;
    int root=local?max(0,(*start-2047)/16):0;
    int beg=*start+r0, end=min(*start+rows,beg+16);
    int first=local ? max(0,beg-2047) : 0;
    int qr=min(r0+g,rows-1),qs=min(r0+g+8,rows-1);
    uint4 query[8];
    #pragma unroll
    for(int i=0;i<8;i++){
        auto p=q+h*64+i*8+t;
        query[i]=make_uint4(p[qr*2048],p[qs*2048],p[qr*2048+4],p[qs*2048+4]);
    }
    float acc[16][4]={}, high[2]={-1.e30f,-1.e30f}, denom[2]={};
    for(int base=first/16*16;base<end;base+=16) {
        float score[2][4]={};
        auto p=panels+((base/16-root)*2+h/16)*512+lane;
        #pragma unroll
        for(int j=0;j<8;j++){
            auto b=p[j*32];
            mac16(score[0],query[j],make_uint2(b.x,b.y));
            mac16(score[1],query[j],make_uint2(b.z,b.w));
        }
        unsigned weights[4];
        #pragma unroll
        for(int a=0;a<2;a++){
            int pos=beg+g+8*a;
            float m=high[a];
            #pragma unroll
            for(int b=0;b<2;b++){
                #pragma unroll
                for(int j=0;j<2;j++){
                    int key=base+b*8+2*t+j;
                    bool ok=key<=pos && (!local || key>=pos-2047);
                    float v=ok ? score[b][a*2+j]*0.08838834764831845f : -1.e30f;
                    score[b][a*2+j]=v;
                    m=fmaxf(m,v);
                }
            }
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,1));
            m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,2));
            float old=__expf(high[a]-m);
            high[a]=m;
            denom[a]*=old;
            #pragma unroll
            for(int b=0;b<2;b++){
                float u=score[b][a*2],v=score[b][a*2+1];
                float x=u==-1.e30f ? 0.f : __expf(u-m);
                float y=v==-1.e30f ? 0.f : __expf(v-m);
                weights[2*b+a]=bf2(x,y);
                denom[a]+=x+y;
            }
            #pragma unroll
            for(int j=0;j<16;j++){
                acc[j][2*a]*=old;
                acc[j][2*a+1]*=old;
            }
        }
        uint4 probs=make_uint4(weights[0],weights[1],weights[2],weights[3]);
        #pragma unroll
        for(int j=0;j<8;j++){
            auto b=p[256+j*32];
            mac16(acc[2*j],probs,make_uint2(b.x,b.y));
            mac16(acc[2*j+1],probs,make_uint2(b.z,b.w));
        }
    }
    #pragma unroll
    for(int a=0;a<2;a++){
        int row=r0+g+8*a;
        float d=denom[a];
        d+=__shfl_xor_sync(0xffffffff,d,1);
        d+=__shfl_xor_sync(0xffffffff,d,2);
        if(row<rows){
            float invd=1.f/d;
            #pragma unroll
            for(int i=0;i<16;i++){
                int col=h*128+i*8+2*t;
                const u16* gate=z+row*8704+4608+col;
                float x=acc[i][2*a]*invd/(1.f+__expf(-scaled(gate[0],gains,row)));
                float y=acc[i][2*a+1]*invd/(1.f+__expf(-scaled(gate[1],gains,row)));
                ((unsigned*)out)[row*2048+col/2]=bf2(x,y);
            }
        }
    }
}


// ---------- On-demand Muse Glimmer 1.5 Vision Encoder kernels ----------
// Appended cleanly so no existing text/decode kernel is altered.

__device__ inline float e4_signed(u8 x) {
    unsigned sign = (x & 0x80u) << 24;
    unsigned mag = x & 0x7fu;
    float v = mag < 8u ? mag * (1.f / 512.f) : __uint_as_float((mag + 960u) << 20);
    return __uint_as_float(__float_as_uint(v) | sign);
}

__device__ inline float ue8m0(u8 s) {
    return s == 0 ? ldexpf(1.f, -127) : __uint_as_float(unsigned(s) << 23);
}

// Dequantize MXFP8 (E4M3FN signed + per-32 UE8M0 scale_inv) to BF16.
extern "C" __global__ void unpack_mxfp8(const u8* w, const u8* scale_inv,
                                        u16* out, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx - r * cols;
    float s = ue8m0(scale_inv[r * (cols / 32) + (c / 32)]);
    out[idx] = rb(e4_signed(w[idx]) * s);
}

// Standard affine LayerNorm with eps=1e-5 for the vision tower (dim multiple of 256 or arbitrary).
extern "C" __global__ void vision_layernorm(const u16* x, const u16* weight,
                                            const u16* bias, u16* out, int dim) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int wid = t >> 5, lane = t & 31;
    const u16* xr = x + (size_t)row * dim;
    u16* yr = out + (size_t)row * dim;

    float sum = 0.f;
    for (int i = t; i < dim; i += 256) sum += bf(xr[i]);
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        sum += __shfl_xor_sync(0xffffffff, sum, mask);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = sum;
    __syncthreads();
    float mean = 0.f;
    if (wid == 0) {
        float v = lane < 8 ? sm[lane] : 0.f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, mask);
        sm[0] = v / (float)dim;
    }
    __syncthreads();
    mean = sm[0];

    float var = 0.f;
    for (int i = t; i < dim; i += 256) {
        float d = bf(xr[i]) - mean;
        var += d * d;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        var += __shfl_xor_sync(0xffffffff, var, mask);
    if (lane == 0) sm[wid] = var;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 8 ? sm[lane] : 0.f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, mask);
        sm[0] = rsqrtf(v / (float)dim + 1.e-5f);
    }
    __syncthreads();
    float inv_std = sm[0];
    for (int i = t; i < dim; i += 256) {
        float v = (bf(xr[i]) - mean) * inv_std;
        yr[i] = rb(v * bf(weight[i]) + bf(bias[i]));
    }
}

// Gather rows src[idx[r], :] -> dst[r, :].
extern "C" __global__ void vision_gather(const u16* src, const int* idx,
                                         u16* dst, int n, int dim) {
    int row = blockIdx.x;
    if (row >= n) return;
    int srow = idx[row];
    const u16* s = src + (size_t)srow * dim;
    u16* d = dst + (size_t)row * dim;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) d[i] = s[i];
}

// Add Q/K/V biases and apply 2D axial RoPE (rotate_half) on Q and K.
// Grid: (n, 16, 1), block: 48 (head_dim=96).
extern "C" __global__ void vision_bias_rope(u16* q, u16* k, u16* v,
                                            const u16* qb, const u16* kb, const u16* vb,
                                            const float* cos_tbl, const float* sin_tbl,
                                            int n) {
    int row = blockIdx.x;
    int head = blockIdx.y;
    int j = threadIdx.x;
    if (row >= n || j >= 48) return;
    size_t base = (size_t)row * 1536 + head * 96;
    int b0 = head * 96 + j;
    int b1 = b0 + 48;
    float q0 = bf(q[base + j]) + bf(qb[b0]);
    float q1 = bf(q[base + j + 48]) + bf(qb[b1]);
    float k0 = bf(k[base + j]) + bf(kb[b0]);
    float k1 = bf(k[base + j + 48]) + bf(kb[b1]);
    size_t rbase = (size_t)row * 96;
    float c0 = cos_tbl[rbase + j], s0 = sin_tbl[rbase + j];
    float c1 = cos_tbl[rbase + j + 48], s1 = sin_tbl[rbase + j + 48];
    q[base + j] = rb(q0 * c0 - q1 * s0);
    q[base + j + 48] = rb(q1 * c1 + q0 * s1);
    k[base + j] = rb(k0 * c0 - k1 * s0);
    k[base + j + 48] = rb(k1 * c1 + k0 * s1);
    v[base + j] = rb(bf(v[base + j]) + bf(vb[b0]));
    v[base + j + 48] = rb(bf(v[base + j + 48]) + bf(vb[b1]));
}

// Non-causal segmented multi-head attention (16 heads, head_dim=96).
// Grid: (n, 16, 1) to respect CUDA gridDim.y <= 65535; block: 128 (4 warps).
extern "C" __global__ void vision_attn(const u16* q, const u16* k, const u16* v,
                                       u16* out, const int* seg_start, const int* seg_end,
                                       int n) {
    int row = blockIdx.x;
    int head = blockIdx.y;
    if (row >= n) return;
    int t = threadIdx.x;
    int wid = t >> 5, lane = t & 31;
    size_t qbase = (size_t)row * 1536 + head * 96;
    float q0 = bf(q[qbase + lane]);
    float q1 = bf(q[qbase + lane + 32]);
    float q2 = bf(q[qbase + lane + 64]);

    float m = -1.e30f, l = 0.f;
    float a0 = 0.f, a1 = 0.f, a2 = 0.f;
    int s0 = seg_start[row];
    int s1 = seg_end[row];
    const float scale = 0.10206207261596575f; // 1 / sqrt(96)

    for (int ki = s0 + wid; ki < s1; ki += 4) {
        size_t kbase = (size_t)ki * 1536 + head * 96;
        float dot = q0 * bf(k[kbase + lane])
                  + q1 * bf(k[kbase + lane + 32])
                  + q2 * bf(k[kbase + lane + 64]);
        #pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1)
            dot += __shfl_xor_sync(0xffffffff, dot, mask);
        float sc = dot * scale;
        float m_new = fmaxf(m, sc);
        float p_old = l > 0.f ? __expf(m - m_new) : 0.f;
        float p_cur = __expf(sc - m_new);
        l = l * p_old + p_cur;
        a0 = a0 * p_old + p_cur * bf(v[kbase + lane]);
        a1 = a1 * p_old + p_cur * bf(v[kbase + lane + 32]);
        a2 = a2 * p_old + p_cur * bf(v[kbase + lane + 64]);
        m = m_new;
    }

    __shared__ float sm_m[4], sm_l[4], sm_a[4][96];
    if (lane == 0) {
        sm_m[wid] = m;
        sm_l[wid] = l;
    }
    sm_a[wid][lane] = a0;
    sm_a[wid][lane + 32] = a1;
    sm_a[wid][lane + 64] = a2;
    __syncthreads();

    if (wid == 0) {
        float m_all = -1.e30f;
        #pragma unroll
        for (int w = 0; w < 4; w++)
            if (sm_l[w] > 0.f) m_all = fmaxf(m_all, sm_m[w]);
        float l_all = 0.f;
        float o0 = 0.f, o1 = 0.f, o2 = 0.f;
        #pragma unroll
        for (int w = 0; w < 4; w++) {
            if (sm_l[w] > 0.f) {
                float wk = __expf(sm_m[w] - m_all);
                l_all += sm_l[w] * wk;
                o0 += sm_a[w][lane] * wk;
                o1 += sm_a[w][lane + 32] * wk;
                o2 += sm_a[w][lane + 64] * wk;
            }
        }
        float inv_l = l_all > 0.f ? 1.f / l_all : 0.f;
        out[qbase + lane] = rb(o0 * inv_l);
        out[qbase + lane + 32] = rb(o1 * inv_l);
        out[qbase + lane + 64] = rb(o2 * inv_l);
    }
}

extern "C" __global__ void vision_add_bias_residual(const u16* y, const u16* bias,
                                                    u16* x, int total, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = bf(x[i]) + bf(y[i]) + (bias ? bf(bias[i % dim]) : 0.f);
    x[i] = rb(v);
}

extern "C" __global__ void vision_bias_gelu(u16* x, const u16* bias,
                                            int total, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    float v = bf(x[i]) + (bias ? bf(bias[i % dim]) : 0.f);
    x[i] = rb(0.5f * v * (1.f + erff(v * 0.7071067811865475f)));
}

// Weightless RMSNorm (perception_emb_norm) matching MuseGlimmerRMSNorm(eps=1e-5, with_scale=False).
extern "C" __global__ void vision_rmsnorm(u16* x, int dim) {
    int row = blockIdx.x;
    int t = threadIdx.x;
    int wid = t >> 5, lane = t & 31;
    u16* xr = x + (size_t)row * dim;
    float ss = 0.f;
    for (int i = t; i < dim; i += 256) {
        float v = bf(xr[i]);
        ss += v * v;
    }
    #pragma unroll
    for (int mask = 16; mask > 0; mask >>= 1)
        ss += __shfl_xor_sync(0xffffffff, ss, mask);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float v = lane < 8 ? sm[lane] : 0.f;
        #pragma unroll
        for (int mask = 4; mask > 0; mask >>= 1)
            v += __shfl_xor_sync(0xffffffff, v, mask);
        sm[0] = rsqrtf(v / (float)dim + 1.e-5f);
    }
    __syncthreads();
    float z = sm[0];
    for (int i = t; i < dim; i += 256) xr[i] = rb(bf(xr[i]) * z);
}

// Overwrite residual and pre-normed input x at vision token rows inside a prefill chunk.
// Grid: num_vis, block: 256 (D = 6656 = 26 * 256).
extern "C" __global__ void scatter_vision_embed(const u16* vis_embeds, const int* vis_rows,
                                                float* residual, u16* x, const float* pre) {
    int idx = blockIdx.x;
    int row = vis_rows[idx];
    int t = threadIdx.x;
    float v[26], ss = 0.f;
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        int i = t + j * 256;
        float a = bf(vis_embeds[(size_t)idx * 6656 + i]);
        v[j] = a;
        ss += a * a;
    }
    float u = pre ? inv(ss, 1.e-5f) : 1.f;
    #pragma unroll
    for (int j = 0; j < 26; j++) {
        int i = t + j * 256;
        size_t p = (size_t)row * 6656 + i;
        residual[p] = v[j];
        if (pre) x[p] = rb(v[j] * u * pre[i]);
    }
}