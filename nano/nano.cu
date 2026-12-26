// QALT Nano SM86 backend. Greedy or sampled target, pipeline prefill and verified drafts.
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include "compute.cuh"
namespace qalt {
struct Weight { uint64_t offset,bytes; int file,type,in,out,count; tc::Byte* ptr; };
}
#include "qalt_math.cuh"
#include <cub/device/device_radix_sort.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/block/block_reduce.cuh>
#include <algorithm>
#include <cstdint>
#include <vector>
#include <map>
#include <memory>
#include <cstring>
#include <cmath>
#include <type_traits>
#ifdef NANO_PROFILE
#include <chrono>
#include <sstream>
#endif
namespace nano {
using namespace std;
using B=unsigned char;
using F=float*;
#ifndef QALT_NANO_CONTEXT
#define QALT_NANO_CONTEXT 131072
#endif
static_assert(QALT_NANO_CONTEXT==131072 || QALT_NANO_CONTEXT==262144);
extern "C" int context_nano(){return QALT_NANO_CONTEXT;}
constexpr int D=3072, C=QALT_NANO_CONTEXT, H=24, R=16896, S=24*64*128, V=262144;
constexpr int STATE=S+R*3;
#define CK(x) do {auto err_=(x); if(err_!=cudaSuccess)throw runtime_error(string(#x)+": "+cudaGetErrorString(err_));}while(0)
#define CK_BLAS(x) do {auto rc_=(x); if(rc_!=CUBLAS_STATUS_SUCCESS)throw runtime_error(string(#x)+": "+cublasGetStatusString(rc_));}while(0)
#include "profile.cuh"
struct W{ B* p; int t,k,m,e; F f()const{return (F)p;} };
template<typename T> T* mem(size_t n){T *p;CK(cudaMalloc(&p,n*sizeof(T)));return p;}
struct KV {half *k,*v;uint2 *ik;};
struct Layer{
 map<string,W> w;W operator()(string k){return w.at(k+".weight");}
 F f(string k){return (*this)(k).f();} F b(string k){return w.at(k+".bias").f();}
 F st=nullptr,back=nullptr;
 half *kv=nullptr;
 int kv_cap=0;
 void allocate_kv(int cap){kv=mem<half>(size_t(cap)*640);kv_cap=cap;}
 KV planes()const{
  return {kv,kv+size_t(kv_cap)*256,reinterpret_cast<uint2*>(kv+size_t(kv_cap)*512)};
 }
};
__device__ float ws(float v){for(int i=16;i;i>>=1)v+=__shfl_xor_sync(~0,v,i);return v;}
__device__ float wm(float v){for(int i=16;i;i>>=1)v=fmaxf(v,__shfl_xor_sync(~0,v,i));return v;}
__device__ float reduce(float x,bool mx=false){
 __shared__ float r[32];int i=threadIdx.x;
 x=mx?wm(x):ws(x); __syncthreads();if(!(i%32))r[i/32]=x;__syncthreads();
 float v=i%32<blockDim.x/32?r[i%32]:(mx?-CUDART_INF_F:0.f);
 return mx?wm(v):ws(v);
}
__device__ float sigmoid(float v){return 1.f/(1.f+__expf(-v));}
__device__ float act(float x){float a=16.f*tanhf(fmaxf(x,0.f)/16.f);return a*a;}
template<int T> __device__ void unpack(const B* w,int k,float *v){
 if constexpr(T==0){
  for(int j=0;j<8;j++)v[j]=((const float*)w)[k+j];
 }else if constexpr(T==39){
  w+=17*(k/32);float a=ldexpf(0.5f,int(w[0])-127);
  for(int j=0;j<8;j++){
   int b=(w[1+(k+j)%16]>>(k%32>=16?4:0))&15;
   int q=(0x0c08060403020100ULL>>(8*(b&7)))&255;
   v[j]=(b&8?-a:a)*q;
  }
 }else qalt::channels<T>(w,k,v);
}
// Radix-sort the token assignments so adjacent CTAs read the same expert.
// The original positions and the weighted reduction order never change.
__global__ void group_ids(int *ids,int *perm,int n){
 using Sort=cub::BlockRadixSort<unsigned,512,16>;
 __shared__ typename Sort::TempStorage tmp;
 unsigned a[16];
 for(int j=0;j<16;j++){int i=threadIdx.x*16+j;a[j]=i<n?unsigned((ids[i]<<13)|i):0xffffffffu;}
 Sort(tmp).Sort(a,0,22);
 for(int j=0;j<16;j++){int i=threadIdx.x*16+j;if(i<n)perm[i]=a[j]&8191;}
}
// 8 Q8 blocks per warp, binary-exact in-place layout conversion at load.
__global__ void repack8(B* data){
 auto w=(unsigned short*)(data+size_t(blockIdx.x)*272);
 int i=threadIdx.x;
 unsigned short pair=w[(i/16)*17+1+i%16];
 unsigned short scale=i<8?w[i*17]:0;
 __syncthreads();
 w[i]=pair;
 if(i<8)w[128+i]=scale;
}
void pack(W a,size_t bytes){
 if(a.t!=8)return;
 if(bytes%272||a.k%256)throw runtime_error("unaligned Q8");
 repack8<<<bytes/272,128>>>(a.p);
 CK(cudaGetLastError());CK(cudaDeviceSynchronize());
}
__device__ __forceinline__ unsigned h2bits(half2 v){unsigned u;memcpy(&u,&v,4);return u;}
__device__ __forceinline__ half2 bits2h(unsigned v){half2 u;memcpy(&u,&v,4);return u;}
// 1024 + byte is exact for the entire unsigned byte range, including
// the larger IQ3_XXS codebook entries. Apply signs before widening.
__device__ __forceinline__ void signed_grid(unsigned code,unsigned signs,float* v){
 #pragma unroll
 for(int i=0;i<2;i++){
  unsigned u=__byte_perm(code,0x64646464,i?0x4342:0x4140);
  half2 mag=__hsub2(bits2h(u),bits2h(0x64006400));
  unsigned mask=((signs&1)<<15)|((signs&2)<<30);
  float2 pair=__half22float2(bits2h(h2bits(mag)^mask));
  v[i*2]=pair.x;v[i*2+1]=pair.y;
  signs>>=2;
 }
}
// All callers process one aligned 256-element block per full warp.
template<int T,bool Scaled>__device__ __forceinline__ float iq_codes(const B* w,int k,float *v){
 const B*b=w+(k>>8)*(T==18?98:110);
 int l=(k>>3)&31,g=l>>2;
 unsigned pair=tc::u16(b+2+2*l),signs,aa,bb;
 float d=tc::f16(tc::u16(b));
 float scale;
 if constexpr(T==18){
  // Blocks are 98 bytes, so the metadata has only 2-byte alignment.
  unsigned meta=tc::u16(b+66+4*g)|(tc::u16(b+68+4*g)<<16);
  signs=(meta>>(7*(l&3)))&127;signs|=(__popc(signs)&1)<<7;
  scale=d*(float(meta>>28)+.5f)*.5f;
  aa=__ldg(tc::iq3xxs_grid+(pair&255));bb=__ldg(tc::iq3xxs_grid+(pair>>8));
 }else{
  signs=b[74+l];unsigned high=b[66+g]>>(2*(l&3));
  scale=d*(1+2*((b[106+g/2]>>(4*(g%2)))&15));
  aa=__ldg(qalt::iq3s_grid+(pair&255)+256*(high&1));
  bb=__ldg(qalt::iq3s_grid+(pair>>8)+128*(high&2));
 }
 if constexpr(T==18&&Scaled){
  #pragma unroll
  for(int j=0;j<8;j++){
   unsigned q=((j<4?aa:bb)>>(8*(j&3)))&255;
   float signscale=__uint_as_float(__float_as_uint(scale)^((signs<<(31-j))&0x80000000u));
   v[j]=signscale*float(q);
  }
 }else{
  signed_grid(aa,signs,v);signed_grid(bb,signs>>4,v+4);
  if constexpr(Scaled){
   #pragma unroll
   for(int j=0;j<8;j++)v[j]*=scale;
  }
 }
 return scale;
}
template<int T>__device__ __forceinline__ void compact(const B* w,int k,float *v){
 if constexpr(T==18||T==21){
  iq_codes<T,true>(w,k,v);
 }else if constexpr(T==8){
  const B *b=w+(k>>8)*272;int offset=k&255;
  uint2 u=__ldg((const uint2*)(b+offset));
  float scale=tc::f16(tc::u16(b+256+2*(offset/32)));
  #pragma unroll
  for(int j=0;j<8;j++)v[j]=scale*(signed char)((j<4?u.x:u.y)>>(8*(j&3)));
 }else unpack<T>(w,k,v);
}
// Slot numbers are absolute offsets into the two original top-10 lists.
struct PairJob {int expert,slot0,slot1;};
struct PairList {int count; PairJob jobs[20];};
__global__ void pair_jobs(const int* ids,PairList* desc){
 int i=threadIdx.x;
 int expert=i<20?ids[i]:-1;
 int match=-1;
 #pragma unroll
 for(int j=0;j<10;j++){
  int other=__shfl_sync(~0u,expert,i<10?10+j:j);
  if(expert==other)match=i<10?10+j:j;
 }
 unsigned keep=__ballot_sync(~0u,i<10||(i<20&&match<0));
 if(!i)desc->count=__popc(keep);
 if(keep&(1u<<i))desc->jobs[__popc(keep&((1u<<i)-1))]={expert,i,match};
}
__device__ __forceinline__ void dot8(float &v,const float *a,const float *x){
 const auto *p=reinterpret_cast<const float4*>(x);
 float4 lo=__ldg(p),hi=__ldg(p+1);
 v+=a[0]*lo.x;v+=a[1]*lo.y;v+=a[2]*lo.z;v+=a[3]*lo.w;
 v+=a[4]*hi.x;v+=a[5]*hi.y;v+=a[6]*hi.z;v+=a[7]*hi.w;
}
template<int T,bool Both> __device__ __forceinline__ void pair_dot(
 const B *w,const float *x,F y,int k,int m,int cols,bool relu,PairJob job,int row){
 int z=job.slot0,next=job.slot1,lane=threadIdx.x;
 auto p=x+(cols==1?z/10:z)*k;
 float v=0,b=0;
 for(int j=lane*8;j<k;j+=256){
  float a[8];compact<T>(w,j,a);
  dot8(v,a,p+j);
  if constexpr(Both)dot8(b,a,x+(cols==1?next/10:next)*k+j);
 }
 v=ws(v);if(!lane)y[z*m+row]=relu?act(v):v;
 if constexpr(Both){b=ws(b);if(!lane)y[next*m+row]=relu?act(b):b;}
}
template<int T> __global__ void together(const B* __restrict__ w,const float* __restrict__ x,F y,int k,int m,int pitch,const PairList* desc,int cols,bool relu){
 int row=blockIdx.x*4+threadIdx.y,g=blockIdx.y;
 if(g>=desc->count||row>=m)return;
 PairJob job=desc->jobs[g];
 w+=(size_t(job.expert)*m+row)*pitch;
 if(job.slot1>=0)pair_dot<T,true>(w,x,y,k,m,cols,relu,job,row);
 else pair_dot<T,false>(w,x,y,k,m,cols,relu,job,row);
}
template<int T,int N> __global__ void gemv(const B* __restrict__ w,const float* __restrict__ x,F y,int k,int m,int pitch,int* ids,int cols,bool relu,int *perm=nullptr){
 int row=blockIdx.x*4+threadIdx.y, lane=threadIdx.x;
 if(row>=m)return;
 const int z=perm?perm[blockIdx.y]:blockIdx.y;
 if(ids){w+=size_t(ids[z])*m*pitch;x+=(cols==1?z/10:z)*k;y+=z*m;}
 w+=size_t(row)*pitch;
 if constexpr(N==8){x+=blockIdx.y*N*k;y+=blockIdx.y*N*m;}
 float v[N]={};
 for(int j=lane*8;j<k;j+=256){
  float a[8];compact<T>(w,j,a);
  #pragma unroll
  for(int t=0;t<N;t++)dot8(v[t],a,x+t*k+j);
 }
 #pragma unroll
 for(int t=0;t<N;t++){float a=ws(v[t]);if(!lane)y[t*m+row]=relu?act(a):a;}
}
// Identical accumulation for projections and vocabulary rows.
template<int N> __device__ __forceinline__ void q8_dot(const B* w,const float* x,float (&v)[N]){
 for(int j=threadIdx.x*8;j<D;j+=256){
  float a[8];compact<8>(w,j,a);
  #pragma unroll
  for(int t=0;t<N;t++)dot8(v[t],a,x+t*D+j);
 }
}
struct Projection {W w; F y;};
template<int M> struct Projections {Projection mat[M];};
template<int N,int K_MATS>
__global__ void gemv8_fused(Projections<K_MATS> group,const float* __restrict__ x){
 int lane=threadIdx.x,warp=threadIdx.y,row=4*blockIdx.x+warp;
 Projection proj=group.mat[0];
 #pragma unroll
 for(int i=1;i<K_MATS;i++){
  if(row>=proj.w.m){row-=proj.w.m;proj=group.mat[i];}
 }
 if(row>=proj.w.m)return;
 const B* w=proj.w.p+size_t(row)*(D/256*272);
 float v[N]={};
 q8_dot(w,x,v);
 #pragma unroll
 for(int t=0;t<N;t++){
  float sum=ws(v[t]);
  if(!lane)proj.y[t*proj.w.m+row]=sum;
 }
}
__global__ void combine(F x,F y,F out,int n){int i=blockIdx.x*256+threadIdx.x;if(i<n)out[i]=x[i]+y[i];}
// Preserve the channel order of norm(), keeping the twelve sums in registers.
// Routed decode reads two independent projections of the same residual.
template<bool Read,bool Pair=false> __global__ void rms3072(F x,F scale,F y,F read,
                                                       F s2=nullptr,F y2=nullptr,F r2=nullptr){
 if constexpr(Pair)if(blockIdx.y){scale=s2;y=y2;read=r2;}
 int t=blockIdx.x,i=threadIdx.x;
 x+=t*D*(Read?3:1);y+=t*D;
 float vals[12],ss=0;
 #pragma unroll
 for(int k=0;k<12;k++){
  int j=i+k*256;
  float a=Read?x[3*j]*read[0]+x[3*j+1]*read[1]+x[3*j+2]*read[2]:x[j];
  vals[k]=a;ss+=a*a;
 }
 float inv=rsqrtf(fmaxf(0.f,reduce(ss)/D)+1.e-5f);
 #pragma unroll
 for(int k=0;k<12;k++){int j=i+k*256;y[j]=vals[k]*inv*scale[j];}
}
__global__ void norm(F x,F scale,F y,int d,F bias,F read,F gate){
 int t=blockIdx.x,i=threadIdx.x;
 x+=t*d*(read?3:1);y+=t*d;
 float vals[12],ss=0,sm=0;
 for(int j=i;j<d;j+=256){
  float a=read?x[3*j]*read[0]+x[3*j+1]*read[1]+x[3*j+2]*read[2]:x[j];
  if(gate){float g=gate[t*d+j];a*=g*sigmoid(g);}
  vals[j/256]=a;ss+=a*a;sm+=a;
 }
 float mu=bias?reduce(sm)/d:0;
 float inv=rsqrtf(fmaxf(0.f,reduce(ss)/d-mu*mu)+(bias?1.e-6f:1.e-5f));
 for(int j=i;j<d;j+=256)y[j]=(vals[j/256]-mu)*inv*scale[j]+(bias?bias[j]:0);
}
__device__ __forceinline__ void mix_channel(F x,int i,float delta,half *mat,F w){
 float a=x[i*3],b=x[i*3+1],c=x[i*3+2];
 for(int k=0;k<3;k++)x[i*3+k]=a*__half2float(mat[3*k])+b*__half2float(mat[3*k+1])+c*__half2float(mat[3*k+2])+delta*w[k];
}
__global__ void mix(F x,F delta,half *mat,F w){
 int i=blockIdx.x*256+threadIdx.x;
 mix_channel(x,i,delta[i],mat,w);
}
__global__ void combine_mix(F s,F a,F b,half *m,F w){
 int i=blockIdx.x*256+threadIdx.x;
 mix_channel(s,i,__fadd_rn(a[i],b[i]),m,w);
}
__global__ void embed(const B* emb,int* tok,F x,int copies){
 int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
 const B *p=emb+size_t(tok[t])*3264+i/32*34;
 float v=tc::f16(tc::u16(p))*(signed char)p[2+i%32];
 for(int j=0;j<copies;j++)x[(t*D+i)*copies+j]=v;
}
// Sorted warp lists. At each merge step only the winning list advances.
__global__ void route(F z,F bias,int *ids,F scales){
 int i=threadIdx.x,t=blockIdx.x,lane=i%32,warp=i/32;
 float prob=sigmoid(z[t*512+i]),score=fmaxf(prob+bias[i],-CUDART_INF_F);
 __shared__ float probs[512],values[10][16],tmp[10];
 __shared__ int index[10][16];
 probs[i]=prob;
 #pragma unroll
 for(int a=0;a<10;a++){
  float best=wm(score);
  int winner=__ffs(__ballot_sync(~0u,score==best))-1;
  if(lane==winner){
   values[a][warp]=best;index[a][warp]=i;score=-CUDART_INF_F;
  }
 }
 __syncthreads();
 if(warp)return;
 int cursor=0;
 #pragma unroll
 for(int a=0;a<10;a++){
  float value=lane<16?values[cursor][lane]:-CUDART_INF_F;
  float best=wm(value);
  // Lower warp number implies lower expert id, including signed-zero ties.
  int winner=__ffs(__ballot_sync(~0u,value==best))-1;
  if(lane==winner){
   int idx=index[cursor++][lane];ids[t*10+a]=idx;tmp[a]=probs[idx];
  }
 }
 __syncwarp();
 if(i<10){float sum=0;for(int j=0;j<10;j++)sum+=tmp[j];scales[t*10+i]=3.16f*tmp[i]/fmaxf(sum,1.e-6f);}
}
__global__ void merge(F x,F scales,F y){
 int t=blockIdx.y,i=blockIdx.x*256+threadIdx.x;
 float v=0;
 for(int j=0;j<10;j++)v+=x[(t*10+j)*768+i]*scales[t*10+j];
 y[t*768+i]=v;
}
__global__ void convolve(F q,F k,F v,F weights,F st,F back,F out,int n,bool save){
 int i=blockIdx.x*256+threadIdx.x;
 float a=st[i*3],b=st[i*3+1],c=st[i*3+2];weights+=4*i;
 for(int t=0;t<n;t++){
  float u=i<D?q[t*D+i]:i<12288?k[t*9216+i-D]:v[t*4608+i-12288];
  float p=a*weights[0]+b*weights[1]+c*weights[2]+u*weights[3];
  out[t*R+i]=p*sigmoid(p);a=b;b=c;c=u;
  if(save&&t<n-1){auto *snap=back+size_t(t)*STATE;snap[3*i]=a;snap[3*i+1]=b;snap[3*i+2]=c;}
 }
 st[i*3]=a;st[i*3+1]=b;st[i*3+2]=c;
}
__device__ __forceinline__ float conv_input(F q,F k,F v,int t,int i){
 return i<D?q[t*D+i]:i<12288?k[t*9216+i-D]:v[t*4608+i-12288];
}
__global__ void convolve_pre(F q,F k,F v,F weights,const float* st,F out){
 int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
 weights+=4*i;
 float a=t<3?st[i*3+t]:conv_input(q,k,v,t-3,i);
 float b=t<2?st[i*3+t+1]:conv_input(q,k,v,t-2,i);
 float c=t<1?st[i*3+t+2]:conv_input(q,k,v,t-1,i);
 float u=conv_input(q,k,v,t,i);
 float p=a*weights[0]+b*weights[1]+c*weights[2]+u*weights[3];
 out[t*R+i]=p*sigmoid(p);
}
// Every CTA must finish reading the incoming history before it is replaced.
__global__ void convolve_state(F q,F k,F v,F st,int n){
 int i=blockIdx.x*256+threadIdx.x;
 #pragma unroll
 for(int j=0;j<3;j++)st[i*3+j]=conv_input(q,k,v,n-3+j,i);
}
__global__ void l2(F x){
 int i=threadIdx.x;
 x+=blockIdx.y*R+blockIdx.x*128;
 float v=x[i];x[i]=v*rsqrtf(reduce(v*v)+1.e-6f);
}
__global__ void delta(F x,F alpha,F beta,F A,F dt,F st,F back,F out,int n,bool save){
 int lane=threadIdx.x,h=blockIdx.x,col=blockIdx.y*4+threadIdx.y;
 int base=(h*64+col)*128+lane;
 float s[4];
 for(int r=0;r<4;r++)s[r]=st[base+32*r];
 for(int t=0;t<n;t++,x+=R){
  float a=alpha[t*H+h]+dt[h];float decay=__expf(A[h]*(a>20?a:log1pf(__expf(a))));
  for(int r=0;r<4;r++)s[r]*=decay;
  #pragma unroll
  for(int b=0;b<3;b++){
   float dot=0,key[4];
   for(int r=0;r<4;r++){key[r]=x[D+(b*H+h)*128+lane+32*r];dot+=s[r]*key[r];}
   float step=(x[12288+(b*H+h)*64+col]-ws(dot))*sigmoid(beta[t*72+b*H+h]);
   for(int r=0;r<4;r++)s[r]+=key[r]*step;
  }
  float u=0;
  for(int r=0;r<4;r++){u+=s[r]*x[h*128+lane+32*r];if(save&&t<n-1)back[t*STATE+base+32*r]=s[r];}
  u=ws(u);if(!lane)out[t*1536+h*64+col]=u*0.08838834765f;
 }
 for(int r=0;r<4;r++)st[base+32*r]=s[r];
}
__global__ void kvstore(KV kv,F k,F v,F ik,const int *pos){
 int i=threadIdx.x,t=blockIdx.x,row=*pos+t;
 kv.k[row*256+i]=k[t*256+i];kv.v[row*256+i]=v[t*256+i];
 if(i<32){
  const float *p=ik+t*128+i;
  uint2 key;
  key.x=__half_as_ushort(__float2half_rn(p[0]))|(unsigned(__half_as_ushort(__float2half_rn(p[32])))<<16);
  key.y=__half_as_ushort(__float2half_rn(p[64]))|(unsigned(__half_as_ushort(__float2half_rn(p[96])))<<16);
  kv.ik[row*32+i]=key;
 }
}
__global__ void index_q(const uint2* keys,F q,F w,F scores,int* ix,int count,int stride=0){
 int i=blockIdx.x*4+threadIdx.y,a=threadIdx.x;
 if(stride){q+=blockIdx.y*512;w+=blockIdx.y*4;scores+=blockIdx.y*stride;count+=blockIdx.y;}
 if(i>=count)return;
 const half* k=reinterpret_cast<const half*>(keys+i*32+a);
 float v=0;
 for(int h=0;h<4;h++){
  float z=0;for(int j=0;j<4;j++)z+=q[h*128+a+32*j]*__half2float(k[j]);
  v+=fmaxf(0.f,ws(z))*w[h];
 }
 if(!a){scores[i]=v;if(ix)ix[i]=i;}
}
// Stable per-token sort. Future positions get -inf and never enter the top 2048.
template<int Threads>__global__ void select_rows(F scores,int* dst,int first){
 using Sort=cub::BlockRadixSort<float,Threads,16,int>;
 __shared__ typename Sort::TempStorage tmp;
 int t=blockIdx.x,base=threadIdx.x*16;
 float v[16];int idx[16];
 #pragma unroll
 for(int i=0;i<16;i++){
  idx[i]=base+i;
  v[i]=base+i<first+t?scores[t*(Threads*16)+base+i]:-CUDART_INF_F;
 }
 Sort(tmp).SortDescending(v,idx);
 if(base<2048){
  #pragma unroll
  for(int i=0;i<16;i++)dst[t*2048+base+i]=idx[i];
 }
}
#include "long_prefill.cuh"
#include "grouped.cuh"
// Up to 2048 causal keys. For long contexts, each token has its own QSA selection.
__global__ void attention(KV kv,F q,F out,int* pos,int *ids,int t0,int offset=0){
 if(ids)ids+=blockIdx.y*2048;
 int head=blockIdx.x,t=t0+blockIdx.y,i=threadIdx.x;
 int n=min(*pos+offset+t+1,2048);q+=(16*t+head)*256;
 __shared__ float sc[2048],query[256];
 query[i]=q[i];__syncthreads();
 float mx=-CUDART_INF_F;
 for(int j=i/32;j<n;j+=8){
  auto *key=kv.k+256*(ids?ids[j]:j);float s=0;
  for(int l=i%32;l<256;l+=32)s+=__half2float(key[l])*query[l];
  float a=ws(s)*0.0625f;mx=fmaxf(mx,a);if(i%32==0)sc[j]=a;
 }
 mx=reduce(mx,true);
 float sum=0;
 for(int j=i;j<n;j+=256){float v=__expf(sc[j]-mx);sc[j]=v;sum+=v;}
 sum=reduce(sum);
 float z=0;
 for(int j=0;j<n;j++)z+=sc[j]*__half2float(kv.v[256*(ids?ids[j]:j)+i]);
 out[(16*t+head)*256+i]=z/sum;
}
__global__ void pick(F logits,int* idx,F val,int vocab){
 int i=threadIdx.x;float best=-CUDART_INF_F;int id=V;
 for(int j=i;j<vocab;j+=1024){float x=logits[blockIdx.x*vocab+j];if(x>best){best=x;id=j;}}
 float maxv=reduce(best,true);int k=int(-reduce(maxv==best?-float(id):-float(V),true));
 if(i==0){idx[blockIdx.x]=k;val[blockIdx.x]=maxv;}
}
struct Predictions {int ids[8];float vals[8];};
static_assert(sizeof(Predictions)==64);
struct Candidate {float val;int id;};
constexpr int SampleK=256,HalfV=V/2;
struct Sampling{
 float temperature,top_p;
 int top_k;
 float penalty;
 const int *recent;
 int n_recent;
 uint64_t seed,pos;
};
struct SampleHalf{
 double sum_exp;
 float max_logit;
 int nonfinite;
 Candidate top[SampleK];
 Candidate omitted; // first excluded entry bounds the exact global prefix
};
struct SampleHistory{int ids[128+7];};

// A token incurs the penalty once, even if it occurs repeatedly in the
// history or the proposed successors. Each block writes just one row.
__global__ void apply_rep_penalty_kernel(F logits,int offset,float pen,SampleHistory history,int n_recent){
 int r=blockIdx.x,i=threadIdx.x;
 if(i>=n_recent+r)return;
 int id=history.ids[i];
 if(id<offset||id>=offset+HalfV)return;
 for(int j=0;j<i;j++)if(history.ids[j]==id)return;
 float &v=logits[r*HalfV+id-offset];
 v=v>0?v/pen:v*pen;
}

// Stable descending radix sort on ascending ids resolves equal logits by
// smaller token id. Canonicalize signed zero without changing the source.
__global__ void sample_keys(const float *row,F keys,int *ids,int offset){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 keys[i]=row[i]==0.f?0.f:row[i];ids[i]=offset+i;
}
__global__ void sample_topk_kernel(const float *sorted,const int *ids,double temperature,
                                   double *partial,SampleHalf *out){
 int i=threadIdx.x;
 if(!blockIdx.x){
  out->top[i]={sorted[i],ids[i]};
  if(!i){
   out->max_logit=sorted[0];
   out->omitted={sorted[SampleK],ids[SampleK]};
  }
 }
 double sum=0;
 for(int j=blockIdx.x*blockDim.x+i;j<HalfV;j+=gridDim.x*blockDim.x){
  double v=sorted[j];
  sum+=isfinite(v)?exp((v-double(sorted[0]))/temperature):CUDART_NAN;
 }
 using Reduce=cub::BlockReduce<double,SampleK>;
 __shared__ typename Reduce::TempStorage temp;
 double s=Reduce(temp).Sum(sum);
 if(!i)partial[blockIdx.x]=s;
}
__global__ void sample_finish(const double *partial,SampleHalf *out){
 using Reduce=cub::BlockReduce<double,SampleK>;
 __shared__ typename Reduce::TempStorage temp;
 double s=Reduce(temp).Sum(partial[threadIdx.x]);
 if(!threadIdx.x){out->sum_exp=s;out->nonfinite=!isfinite(s);}
}

// SplitMix64 at an absolute output position. Rejected speculative rows
// never consume random numbers from subsequent steps.
static double u01(uint64_t seed,uint64_t pos){
 uint64_t z=seed+0x9e3779b97f4a7c15ULL*(pos+1);
 z=(z^(z>>30))*0xbf58476d1ce4e5b9ULL;
 z=(z^(z>>27))*0x94d049bb133111ebULL;
 return double((z^(z>>31))>>11)*0x1.0p-53;
}
static bool higher(Candidate a,Candidate b){
 return a.val>b.val||(a.val==b.val&&a.id<b.id);
}
static int merge_sample(const SampleHalf &a,const SampleHalf &b,Candidate *merged){
 // The two local top-256 lists need not contain the global top 512.
 // Stop before either half could contribute an unseen higher-ranked id.
 Candidate bound=higher(a.omitted,b.omitted)?a.omitted:b.omitted;
 auto end=std::merge(a.top,a.top+SampleK,b.top,b.top+SampleK,merged,higher);
 return int(std::lower_bound(merged,end,bound,higher)-merged);
}
// Return false if this ranked prefix cannot prove the requested cutoff.
// With top-k, nucleus probabilities use the top-k partition function.
static bool sample_ranked(const Candidate *ranked,int count,double total,double temperature,
                          double top_p,int top_k,double uniform,Candidate &chosen){
 auto weight=[&](int i){return std::exp((double(ranked[i].val)-ranked[0].val)/temperature);};
 if(top_k>0){
  int k=min(top_k,V);
  if(count<k)return false;
  count=k;total=0;
  for(int i=0;i<count;i++)total+=weight(i);
 }else if(top_p==1.0&&count<V)return false;
 double retained=0;
 int keep=0;
 do {retained+=weight(keep++);}while(keep<count&&(top_p==1.0||retained<top_p*total));
 if(!top_k&&count<V&&retained<top_p*total)return false;
 double draw=uniform*retained,cumulative=0;
 for(int i=0;i<keep;i++){
  cumulative+=weight(i);
  if(draw<cumulative||i==keep-1){chosen=ranked[i];break;}
 }
 return true;
}
constexpr int VocabRows=8;
// pick starts at (-inf,V) and ignores NaNs and -inf, including all-invalid rows.
__device__ __forceinline__ void consider(Candidate &a,float v,int id){
 if(v>a.val||(v==a.val&&v!=-CUDART_INF_F&&id<a.id))a={v,id};
}
template<int N> __global__ void vocab_argmax_part(const B* __restrict__ w,
 const float* __restrict__ x,Candidate* partial,int m){
 int lane=threadIdx.x,warp=threadIdx.y;
 __shared__ Candidate winners[N][VocabRows];
 Candidate best[N];
 #pragma unroll
 for(int t=0;t<N;t++)best[t]={-CUDART_INF_F,V};
 int r=blockIdx.x*VocabRows+warp;
 if(r<m){
  float v[N]={};
  q8_dot(w+size_t(r)*(D/256*272),x,v);
  #pragma unroll
  for(int t=0;t<N;t++)consider(best[t],ws(v[t]),r);
 }
 #pragma unroll
 for(int t=0;t<N;t++)if(!lane)winners[t][warp]=best[t];
 __syncthreads();
 if(!lane&&warp<N){
  Candidate a=winners[warp][0];
  #pragma unroll
  for(int j=1;j<VocabRows;j++){
   Candidate b=winners[warp][j];consider(a,b.val,b.id);
  }
  partial[warp*gridDim.x+blockIdx.x]=a;
 }
}
template<int N> __global__ void vocab_argmax_final(const Candidate* partial,int count,Predictions* out){
 int t=blockIdx.x,i=threadIdx.x;
 Candidate a={-CUDART_INF_F,V};
 for(int j=i;j<count;j+=blockDim.x){
  Candidate b=partial[t*count+j];consider(a,b.val,b.id);
 }
 float maxv=reduce(a.val,true);
 int id=int(-reduce(maxv==a.val?-float(a.id):-float(V),true));
 if(!i){out->ids[t]=id;out->vals[t]=maxv;}
}
__global__ void gate_heads(F x,F g,F w,F y){
 int i=blockIdx.x*64+threadIdx.x;
 float v=x[i]*g[i]*sigmoid(g[i]);
 float a=rsqrtf(reduce(v*v)*(1.f/64.f)+1.e-5f);
 y[i]=v*a*w[i%1536];
}
__global__ void paircat(F e,F h,F out){int i=blockIdx.x*256+threadIdx.x;int k=(i/D)*2*D+i%D;out[k]=e[i];out[k+D]=h[i];}
#include "flash.cuh"
#include "sm86.cuh"
#include "iq.cuh"
#include "pairatt.cuh"
// Each active expert gets one job. Each additional job costs a full tile.
constexpr int job_cap(int slots,int tile){
 return slots<=512?slots:512+(slots-512)/tile;
}
static_assert(job_cap(5120,16)==800 && job_cap(5120,8)==1088);
struct Card{
 // Wide tiles reuse each IQ3 decode across up to four eight-token panels.
 static constexpr int LargeTile=1024,MaxAct=12288;
 uint4* halfx; Jobs* jobs; int plan=0;
 cublasHandle_t blas;
 B *blas_ws;
 bp taps=nullptr,early=nullptr;
 int id;
 cudaStream_t s;
 Predictions *pred;
 F scratch,streams,hid,emb,logits,vals,score,sorted;
 int *perm,*tokens,*pos,*ids,*chosen,*order,*ranks; void *aux;size_t bytes=0;
 int n=1,start=0;static constexpr int CAP=512;
 static_assert(2*C<=(80896-39936)*CAP);
 static_assert(2*sizeof(DecodeSelection)<=(90112-80896)*CAP*sizeof(float));
 bool fast_decode=true;
 map<int,cudaGraphExec_t> graphs;
 void init(int gpu){
  id=gpu;CK(cudaSetDevice(id));CK(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));
  CK_BLAS(cublasCreate(&blas));
  CK_BLAS(cublasSetStream(blas,s));
  blas_ws=mem<B>(4<<20);
  CK_BLAS(cublasSetWorkspace(blas,blas_ws,4<<20));
  CK_BLAS(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
  halfx=mem<uint4>(CAP*MaxAct/8);jobs=mem<Jobs>(CAP*10+1);
  scratch=mem<float>(CAP*137216);streams=mem<float>(CAP*D*3);hid=mem<float>(CAP*D);emb=mem<float>(CAP*D);
  logits=mem<float>(8*V);
  pred=mem<Predictions>(1);vals=pred->vals;chosen=pred->ids;
  tokens=mem<int>(CAP);pos=mem<int>(1);ids=mem<int>(CAP*10);perm=mem<int>(CAP*10);
  score=mem<float>(C);sorted=mem<float>(C);order=mem<int>(C);ranks=mem<int>(C);
  CK(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,score,sorted,order,ranks,C,0,32,s));aux=mem<B>(bytes);
 }
 F p(int i){static constexpr int off[]={0,3072,6144,9216,18432,27648,39936,80896,90112,93184,96256,99328,111616,114688,114688,114688,114688,117760,120832,126976,130048,133120};return scratch+size_t(off[i])*CAP;}
 void convert_act16(F x,int batch,int k){
  if(k>MaxAct)throw runtime_error("act16 width");
  act16<<<batch*k/2048,256,0,s>>>(x,halfx);
 }
 void convert_bf16(F x,int batch,int k){
  if(k>MaxAct)throw runtime_error("BF16 width");
  act_bf16<<<batch*k/1024,256,0,s>>>(x,reinterpret_cast<bp>(halfx));
 }
 bool use_dense8(W w,int batch)const{
  return (plan&1)&&batch>=16&&batch%16==0&&w.m%8==0;
 }
 template<int NT>void dense_tile(W w,int rows,int offset,F y,bool relu){
  dim3 grid(w.m/8,rows/(16*NT));
  auto x=halfx+offset*w.k/8;
  y+=offset*w.m;
  if(w.m<128||w.m%32){
   dense8<NT,8><<<grid,dim3(32,8),0,s>>>(w.p,x,y,w.k,w.m,relu);
  }else if(w.m%64==0&&(NT==8||(NT==4&&(rows>=256||(w.m/64)*grid.y>=64)))){
   grid.x=w.m/64;
   dense8_tiled<NT,8><<<grid,dim3(32,8),0,s>>>(w.p,x,y,w.k,w.m,relu);
  }else{
   grid.x=w.m/32;
   dense8_tiled<NT,4><<<grid,dim3(32,4),0,s>>>(w.p,x,y,w.k,w.m,relu);
  }
 }
 template<int T>void mul(W w,F x,F y,int batch,int pitch,int *idx,int cols,bool relu,bool have_halfx=false){
  if constexpr(T==0||T==30)if(plan&&batch>=16&&!idx&&!relu){
   const float one=1.f,zero=0.f;
   if constexpr(T==0){
    CK_BLAS(cublasSgemm(blas,CUBLAS_OP_T,CUBLAS_OP_N,w.m,batch,w.k,&one,
                        w.f(),w.k,x,w.k,&zero,y,w.m));
   }else{
    if(!have_halfx)convert_bf16(x,batch,w.k);
    // Enable tensor cores only for explicit BF16 inputs. Restore the
    // pedantic router mode even if the GEMM reports an error.
    CK_BLAS(cublasSetMathMode(blas,CUBLAS_DEFAULT_MATH));
    auto status=cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,w.m,batch,w.k,&one,
        w.p,CUDA_R_16BF,w.k,halfx,CUDA_R_16BF,w.k,&zero,y,CUDA_R_32F,w.m,
        CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    CK_BLAS(cublasSetMathMode(blas,CUBLAS_PEDANTIC_MATH));
    CK_BLAS(status);
   }
   return;
  }
  if constexpr(T==8)if(!idx&&use_dense8(w,batch)){
   if(!have_halfx)convert_act16(x,batch,w.k);
   int lead=batch/64*64;
   // Use all 16-row tiles when even 32-channel CTAs would leave most SMs idle.
   if(w.m>=128&&w.m%32==0&&batch<256&&(w.m/32)*(lead/64)<48)lead=0;
   if(lead>=256&&lead%128==0&&w.m>=1536&&w.m%64==0&&(plan&LargeTile))dense_tile<8>(w,lead,0,y,relu);
   else if(lead)dense_tile<4>(w,lead,0,y,relu);
   if(batch>lead)dense_tile<1>(w,batch-lead,lead,y,relu);
   return;
  }
  if constexpr(T==18||T==21)if((plan&2)&&idx&&n>=16){
   int cap=job_cap(n*10,8);
   grouped<T><<<dim3(w.m/4,cap),dim3(32,4),0,s>>>(w.p,x,y,w.k,w.m,pitch,perm,jobs,cols,relu);return;
  }
  dim3 block(32,4),grid((w.m+3)/4,idx?n*10:1);
  if constexpr(T==18||T==21)if(idx&&n==2){
   together<T><<<grid,block,0,s>>>(w.p,x,y,w.k,w.m,pitch,pair_desc(),cols,relu);return;
  }
  if(batch==1)gemv<T,1><<<grid,block,0,s>>>(w.p,x,y,w.k,w.m,pitch,idx,cols,relu,(idx&&n>=8)?perm:nullptr);
  else if(batch==2)gemv<T,2><<<grid,block,0,s>>>(w.p,x,y,w.k,w.m,pitch,idx,cols,relu);
  else if(batch==4)gemv<T,4><<<grid,block,0,s>>>(w.p,x,y,w.k,w.m,pitch,idx,cols,relu);
  else gemv<T,8><<<dim3(grid.x,batch/8),block,0,s>>>(w.p,x,y,w.k,w.m,pitch,idx,cols,relu);
 }
 void mm(W w,F x,F y,bool relu=false,int cols=0,int batch=0,bool have_halfx=false){
  int k=w.k;int m=cols?1:batch?batch:n;int* ix=cols?ids:nullptr;
  if((k%256)||!(m==1||m==2||m==4||(m%8==0&&m<=CAP)))throw runtime_error("invalid matrix shape");
  switch(w.t){
#define MM(T,P) case T:mul<T>(w,x,y,m,P,ix,cols,relu,have_halfx);break
  MM(0,k*4); MM(8,k/32*34); MM(18,k/256*98); MM(21,k/256*110); MM(30,k*2); MM(39,k/32*17);
#undef MM
  default:throw runtime_error("unsupported precision");
  }
 }
 void rms(F x,F w,F out,int d=D,F bias=nullptr,F read=nullptr,F gate=nullptr){
  NP_GPU(span,id,s,norms_mix);
  if(d==D&&!bias&&!gate){
   if(read)rms3072<true><<<n,256,0,s>>>(x,w,out,read);
   else rms3072<false><<<n,256,0,s>>>(x,w,out,read);
  }else norm<<<n,256,0,s>>>(x,w,out,d,bias,read,gate);
 }
 void read(Layer &l,string which,string name,F out){rms(streams,l.f(name),out,D,nullptr,l.f("hc_"+which+"_read"));}
 void write(Layer &l,string which,F x){NP_GPU(span,id,s,norms_mix);mix<<<n*12,256,0,s>>>(streams,x,(half*)l("hc_"+which+"_mix").p,l.f("hc_"+which+"_write"));}
 void add(F x,F y,F out){NP_GPU(span,id,s,norms_mix);combine<<<n*12,256,0,s>>>(x,y,out,n*D);}
 template<int M>void projections(F x,const Projections<M>& group){
  bool fused=plan==0&&n<=2;
  int rows=0;
  for(auto &a:group.mat){fused&=a.w.t==8&&a.w.k==D;rows+=a.w.m;}
  if(!fused){
   // Only these two paths write halfx. A mixed group must reconvert
   // when either the input stride or the 16-bit format changes.
   int format=-1,stride=0;
   for(auto &a:group.mat){
    W w=a.w;
    bool uses=(w.t==8&&use_dense8(w,n))||(w.t==30&&plan&&n>=16);
    bool ready=uses&&format==w.t&&stride==w.k;
    mm(w,x,a.y,false,0,0,ready);
    if(uses){format=w.t;stride=w.k;}
   }
   return;
  }
  dim3 block(32,4);
  if(n==1)gemv8_fused<1,M><<<(rows+3)/4,block,0,s>>>(group,x);
  else gemv8_fused<2,M><<<(rows+3)/4,block,0,s>>>(group,x);
 }
 void gdp(Layer &l,F x,F out,bool save){
  NP_GPU(span,id,s,gdp_proj);
  projections<6>(x,{{{l("attn_q"),p(3)},{l("attn_k"),p(4)},{l("attn_v"),p(5)},
                     {l("ssm_alpha"),p(7)},{l("ssm_beta"),p(8)},{l("attn_gate"),p(9)}}});
  NP_NEXT(span,gdp_conv_l2);
  if(plan&&n>=16&&!save){
   convolve_pre<<<dim3(66,n),256,0,s>>>(p(3),p(4),p(5),l.f("ssm_conv1d"),l.st+S,p(6));
   convolve_state<<<66,256,0,s>>>(p(3),p(4),p(5),l.st+S,n);
  }else convolve<<<66,256,0,s>>>(p(3),p(4),p(5),l.f("ssm_conv1d"),l.st+S,l.back+S,p(6),n,save);
  l2<<<dim3(96,n),128,0,s>>>(p(6));
  NP_NEXT(span,gdp_delta_gate);
  if((plan&512)&&n>=16&&!save){
   scales_pre<<<n,24,0,s>>>(p(7),p(8),l.f("ssm_a"),l.b("ssm_dt"),(float4*)p(12));
   delta_pre<<<dim3(24,16),dim3(32,4),0,s>>>(p(6),(float4*)p(12),l.st,p(10),n);
  }else delta<<<dim3(24,16),dim3(32,4),0,s>>>(p(6),p(7),p(8),l.f("ssm_a"),l.b("ssm_dt"),l.st,l.back,p(10),n,save);
  gate_heads<<<n*24,64,0,s>>>(p(10),p(9),l.f("ssm_norm"),p(11));
  NP_NEXT(span,gdp_out);
  mm(l("attn_output"),p(11),out);
 }
 void store_kv(Layer &l){
  rms(p(6),l.f("indexer.k_norm"),p(7),128,l.b("indexer.k_norm"));
  kvstore<<<n,256,0,s>>>(l.planes(),p(4),p(5),p(7),pos);
 }
 bool use_splitk(int end)const{
  return fast_decode&&end>=256&&!getenv("QALT_NO_SPLITK_ATT");
 }
 void decode_attention(KV kv,int rows,int *indices,int t0,int offset){
  if(n>2||!use_splitk(start+offset+n)){
   attention<<<dim3(16,rows),256,0,s>>>(kv,p(3),p(8),pos,indices,t0,offset);
   return;
  }
  // p(12) is written by the shared FFN only after attention. The MTP
  // hidden/residuals live at p(19)..p(21), outside this 3072*CAP slot.
  static_assert(2*16*DECODE_SPLITS*sizeof(DecodePart)<=D*CAP*sizeof(float));
  auto parts=reinterpret_cast<DecodePart*>(p(12));
  splitk_decode_part<<<dim3(4,DECODE_SPLITS,rows),256,0,s>>>(kv,p(3),parts,pos,indices,t0,offset);
  splitk_decode_merge<<<dim3(16,rows),256,0,s>>>(parts,p(8),t0);
 }
 // A primed head needs only the query. Its local query row zero can be
 // the second committed token, at device position *pos + offset.
 void mqa(Layer &l,F x,F out,bool primed=false,int offset=0){
  KV kv=l.planes();
  NP_GPU(span,id,s,mqa_proj_kv);
  if(primed)mm(l("attn_q"),x,p(3));
  else{
   projections<4>(x,{{{l("attn_q"),p(3)},{l("attn_k"),p(4)},
                      {l("attn_v"),p(5)},{l("indexer.attn_k"),p(6)}}});
   store_kv(l);
  }
  int first=start+offset,end=first+n;
  int chronological=min(n,max(0,2048-first));
  if(chronological){
   NP_NEXT(span,mqa_attn);
   if((plan&256)&&!offset)grouped_attention<4,16,true><<<dim3(4,chronological),256,0,s>>>(kv,p(3),p(8),nullptr,pos);
   else decode_attention(kv,chronological,nullptr,0,offset);
  }
  if(chronological<n){
   NP_NEXT(span,mqa_index_score);
   rms(x,l.f("indexer.q_norm"),p(9),D,l.b("indexer.q_norm"));
   mm(l("indexer.attn_q_b"),p(9),p(10));mm(l("indexer.proj"),x,p(11));
   bool serial=getenv("QALT_SERIAL_INDEX")!=nullptr;
   if(n<=2&&!serial){
    int rows=n-chronological,base=offset+chronological,stride=4096<<bucket_id(end);
    // p(6) and p(7) are available after kvstore, including at 256K.
    F sc=p(6),q=p(10)+chronological*512,w=p(11)+chronological*4;
    dim3 block(32,4);
    if(rows==1)index_decode<1><<<stride/(4*KeysPerWarp),block,0,s>>>(kv.ik,q,w,sc,pos,base,stride);
    else index_decode<2><<<stride/(4*KeysPerWarp),block,0,s>>>(kv.ik,q,w,sc,pos,base,stride);
    NP_NEXT(span,mqa_select);
    select_decode(sc,ranks,reinterpret_cast<DecodeSelection*>(p(7)),pos,base,stride,rows,s);
    NP_NEXT(span,mqa_attn);
    decode_attention(kv,rows,ranks,chronological,offset);
   }else if(n>=16&&end<=8192&&(plan&16)&&!serial){
    F sc=p(13);int *id=(int*)(sc+8192*CAP);
    int stride=end<=4096?4096:8192,rows=n-chronological;
    index_q<<<dim3((end+3)/4,rows),dim3(32,4),0,s>>>(kv.ik,p(10)+chronological*512,
         p(11)+chronological*4,sc,nullptr,first+chronological+1,stride);
    NP_NEXT(span,mqa_select);
    if(stride==4096)select_rows<256><<<rows,256,0,s>>>(sc,id,first+chronological+1);
    else select_rows<512><<<rows,512,0,s>>>(sc,id,first+chronological+1);
    NP_NEXT(span,mqa_attn);
    if((plan&256)&&!chronological)grouped_attention<4,16><<<dim3(4,n),256,0,s>>>(kv,p(3),p(8),id);
    else attention<<<dim3(16,rows),256,0,s>>>(kv,p(3),p(8),pos,id,chronological);
   }else if(n>=16&&(plan&16)&&!serial){
    int stride=(end+255)&~255;
    int rows=min(n,int((p(8)-p(6))/stride));
    int *id=(int*)p(13);
    auto query=reinterpret_cast<float4*>(p(17));
    pack_query<<<(n+1)/2,dim3(32,8),0,s>>>(p(10),query,n);
    for(int off=0;off<n;off+=rows){
     int batch=min(rows,n-off);
     NP_NEXT(span,mqa_index_score);
     tile_score<8,4,2><<<dim3((first+off+batch+31)/32,(batch+3)/4),dim3(32,4),0,s>>>(
       kv.ik,query+off*128,p(11)+off*4,p(6),first+off+1,stride,batch);
     NP_NEXT(span,mqa_select);
     select_long<<<batch,256,0,s>>>(p(6),id+off*2048,first+off+1,stride);
    }
    NP_NEXT(span,mqa_attn);
    if(plan&256)grouped_attention<4,16><<<dim3(4,n),256,0,s>>>(kv,p(3),p(8),id);
    else attention<<<dim3(16,n),256,0,s>>>(kv,p(3),p(8),pos,id,0);
   }else for(int t=chronological;t<n;t++){
    int len=first+t+1;
    NP_NEXT(span,mqa_index_score);
    index_q<<<(len+3)/4,dim3(32,4),0,s>>>(kv.ik,p(10)+t*512,p(11)+t*4,score,order,len);
    NP_NEXT(span,mqa_select);
    size_t size=bytes;CK(cub::DeviceRadixSort::SortPairsDescending(aux,size,score,sorted,order,ranks,len,0,32,s));
    NP_NEXT(span,mqa_attn);
    decode_attention(kv,1,ranks,t,offset);
   }
  }
  NP_NEXT(span,mqa_out);
  mm(l("attn_output"),p(8),out);
 }
 // perm is idle for two-token batches and outlives both expert projections.
 PairList* pair_desc(){return reinterpret_cast<PairList*>(perm);}
 template<bool OutHalf>void expert_tc(W w,const uint4* x,IQOutput<OutHalf>* y){
  auto launch=[&](auto precision,auto tile){
   constexpr int T=decltype(precision)::value;
   constexpr bool wide=decltype(tile)::value;
   int cap=job_cap(n*10,wide?((plan&LargeTile)?32:16):8);
   int pitch=w.k/256*(T==18?98:110);
   if constexpr(wide)if(plan&LargeTile){
    iqmma<T,wide,OutHalf,4><<<dim3(w.m/64,cap),dim3(32,4),0,s>>>(
      w.p,x,y,w.k,w.m,pitch,perm,jobs,OutHalf?1:10,OutHalf);
    return;
   }
   iqmma<T,wide,OutHalf><<<dim3(w.m/64,cap),dim3(32,4),0,s>>>(
       w.p,x,y,w.k,w.m,pitch,perm,jobs,OutHalf?1:10,OutHalf);
  };
  auto dispatch=[&](auto precision){
   if(plan&8)launch(precision,true_type{});
   else launch(precision,false_type{});
  };
  if(w.t==18)dispatch(integral_constant<int,18>{});
  else dispatch(integral_constant<int,21>{});
 }
 void experts(Layer &l,F routed){
  NP_GPU(span,id,s,moe_router_prep);
  mm(l("ffn_gate_inp"),routed,p(3));route<<<n,512,0,s>>>(p(3),l.b("exp_probs_b"),ids,p(4));
  if(n==2)pair_jobs<<<1,32,0,s>>>(ids,pair_desc());
  if(n>=8)group_ids<<<1,512,0,s>>>(ids,perm,n*10);
  W up=l("ffn_up_exps"),down=l("ffn_down_exps");
  auto iq=[](W w){return (w.t==18||w.t==21)&&w.k%256==0&&w.m%64==0;};
  bool tensor=n>=16&&(plan&4)&&iq(up)&&iq(down);
  if(tensor||(n>=16&&(plan&2))){
   int tile=tensor&&(plan&8)?((plan&LargeTile)?32:16):8;
   batch_jobs<<<1,256,0,s>>>(ids,perm,jobs,n*10,tile);
  }
#ifdef NANO_PROFILE
  if(prof::telemetry_mode){
   if(tensor||(n>=16&&(plan&2)))prof::sample_jobs(jobs,n*10,up.t,down.t,s);
   if(n==2&&(iq(up)||iq(down)))prof::sample_pair(&pair_desc()->count,s);
  }
#endif
  mm(l("ffn_latent_down"),routed,p(5));
  if(tensor){
   convert_act16(p(5),n,up.k);
   NP_NEXT(span,expert(up.t,true));
   expert_tc<true>(up,halfx,reinterpret_cast<half*>(p(6)));
   NP_NEXT(span,expert(down.t,false));
   expert_tc<false>(down,reinterpret_cast<const uint4*>(p(6)),p(7));
  }else{
   NP_NEXT(span,expert(up.t,true));
   mm(up,p(5),p(6),true,1);
   NP_NEXT(span,expert(down.t,false));
   mm(down,p(6),p(7),false,10);
  }
  NP_NEXT(span,moe_merge_up);
  merge<<<dim3(3,n),256,0,s>>>(p(7),p(4),p(8));rms(p(8),l.f("ffn_routed_norm"),p(9),768);
  mm(l("ffn_latent_up"),p(9),p(10));
 }
 void moe(Layer &l,F x,F routed,F out){
  experts(l,routed);
  NP_GPU(span,id,s,shared_dense_ffn);
  mm(l("ffn_up_shexp"),x,p(11),true);
  mm(l("ffn_down_shexp"),p(11),p(12));NP_STOP(span);add(p(10),p(12),out);
 }
 void layer(Layer &l,bool save,int il){
  read(l,"attn","attn_norm",p(0));
  if(taps&&(il==1||il==11||il==20||il==30)){
   const int slot=il==1?0:il==11?1:il==20?2:3;
   collect_readout<<<dim3(12,n),256,0,s>>>(p(0),taps,id?5:2,slot);
  }
  bool routed=l.w.count("hc_moe_read.weight");
  if(routed)read(l,"moe","ffn_pre_exp_norm",p(1));
  if(l.st)gdp(l,p(0),p(2),save);else mqa(l,p(0),p(2));
  write(l,"attn",p(2));
  if(l.w.count("ffn_norm.weight")){
   read(l,"ffn","ffn_norm",p(0));
   if(routed)moe(l,p(0),p(1),p(2));else{NP_GPU(span,id,s,shared_dense_ffn);mm(l("ffn_up"),p(0),p(3),true);mm(l("ffn_down"),p(3),p(2));}
   write(l,"ffn",p(2));
  }
 }
 template<int N>void predict_q8(W out,F x){
  int parts=(out.m+VocabRows-1)/VocabRows;
  auto partial=reinterpret_cast<Candidate*>(logits);
  NP_GPU(span,id,s,output_proj(id));
  vocab_argmax_part<N><<<parts,dim3(32,VocabRows),0,s>>>(out.p,x,partial,out.m);
  NP_NEXT(span,output_pick(id));
  vocab_argmax_final<N><<<N,512,0,s>>>(partial,parts,pred);
 }
 void predict(W out,F x,int count){
  if(out.t==8&&out.k==D){
   if(count==1)return predict_q8<1>(out,x);
   if(count==2)return predict_q8<2>(out,x);
  }
  NP_GPU(span,id,s,output_proj(id));
  mm(out,x,logits,false,0,count);
  NP_NEXT(span,output_pick(id));
  pick<<<count,1024,0,s>>>(logits,chosen,vals,out.m);
 }
 void prime(Layer &l,F prev,F e){
  NP_GPU(span,id,s,mtp_prime);
  rms(e,l.f("nextn.enorm"),p(16));rms(prev,l.f("nextn.hnorm"),p(17));
  paircat<<<n*12,256,0,s>>>(p(16),p(17),p(18));mm(l("nextn.eh_proj"),p(18),p(19));
  rms(p(19),l.f("attn_norm"),p(0));
  projections<3>(p(0),{{{l("attn_k"),p(4)},{l("attn_v"),p(5)},{l("indexer.attn_k"),p(6)}}});
  store_kv(l);
 }
 void head(Layer &l,F prev,F e,F out){
  prime(l,prev,e);
  NP_GPU(span,id,s,mtp_head_rest);
  struct RestoreBatch {int &batch,original; ~RestoreBatch(){batch=original;}} restore{n,n};
  int offset=n-1;
  n-=offset;
  F hidden=p(19)+offset*D;
  mqa(l,p(0)+offset*D,p(2),true,offset);add(hidden,p(2),p(20));
  rms(p(20),l.f("ffn_norm"),p(0));rms(hidden,l.f("ffn_pre_exp_norm"),p(1));
  moe(l,p(0),p(1),p(2));add(p(20),p(2),p(21));
  rms(p(21),l.f("nextn.shared_head_norm"),out+offset*D);
 }
 struct Capture {
  cudaStream_t stream;
  cudaGraph_t graph=nullptr;
  cudaGraphExec_t exec=nullptr;
  bool active=true;
  explicit Capture(cudaStream_t s):stream(s){CK(cudaStreamBeginCapture(s,cudaStreamCaptureModeThreadLocal));}
  void finish(){
   auto status=cudaStreamEndCapture(stream,&graph);active=false;CK(status);
   CK(cudaGraphInstantiate(&exec,graph,0));
  }
  ~Capture(){
   if(active)cudaStreamEndCapture(stream,&graph);
   if(graph)cudaGraphDestroy(graph);
   if(exec)cudaGraphExecDestroy(exec);
  }
 };
 template<class T>void run(int key,T fn){
  if(graphs.count(key)){
   NP_GPU(span,id,s,graph(key)); NP_CPU(launch,graph(key));
   CK(cudaGraphLaunch(graphs.at(key),s));return;
  }
  if(getenv("QALT_NO_GRAPH")||
     (key>=4000&&distance(graphs.lower_bound(4000),graphs.end())>=18)){fn();return;}
  Capture capture(s);
#ifdef NANO_PROFILE
  {prof::CaptureGuard guard;fn();}
#else
  fn();
#endif
  capture.finish();
  graphs.emplace(key,capture.exec);capture.exec=nullptr;
  NP_GPU(span,id,s,graph(key)); NP_CPU(launch,graph(key));
  CK(cudaGraphLaunch(graphs.at(key),s));
 }
 template<class T>void run_context(int key,T fn,bool final_query=false){
  // Recurrent and prime-only graphs have no attention length dependency.
  if(key>=1000&&key<3000){run(key,fn);return;}
  // MTP head() narrows even 4/8-token batches to a single query.
  // Reserve negative banks 0 and 9..14 for split-K, 1..6 for plain indexed.
  bool split=(n<=2||final_query)&&use_splitk(start+n);
  if(start+n<=2048){run(split?-key:key,fn);return;}
  if(start<2048||n>2||getenv("QALT_SERIAL_INDEX")){fn();return;}
  run(-((bucket_id(start+n)+(split?9:1))*4000+key),fn);
 }
};
}
namespace nano {
struct Engine{
 Card dev[2];
 Layer blocks[41],root[2];
 Flash df;
 bool flash=false;
 bp cross[2];
 F embedhost;
 int last=0;
 bool mtp=false;
 F host,prev,seq;
 int next=0,dp=0;
 bool fast=true,at_end=false;
 bool can_undo=false;
#include "overlap.cuh"
#include "lending.cuh"
 void put(int layer,const char* name,int type,int k,int m,int e,void *src,size_t bytes){
  int g=layer<20?0:1;
  auto upload=[&](int j,Layer &l){
   CK(cudaSetDevice(j));auto p=mem<B>(bytes);CK(cudaMemcpy(p,src,bytes,cudaMemcpyHostToDevice));
   l.w[name]={p,type,k,m,e};
   if(strcmp(name,"token_embd.weight"))pack(l.w[name],bytes);
  };
  if(layer==-1){
   if(!strcmp(name,"token_embd.weight")){upload(0,root[0]);if(mtp){
    if(overlap){
     CK(cudaSetDevice(1));B *mem,*ptr;
     CK(cudaHostAlloc(&mem,bytes,cudaHostAllocMapped|cudaHostAllocPortable));memcpy(mem,src,bytes);
     CK(cudaHostGetDevicePointer(&ptr,mem,0));
     root[1].w[name]={ptr,type,k,m,e};
    }else upload(1,root[1]);
   }}
   else if(overlap&&!strcmp(name,"output.weight")){
    CK(cudaSetDevice(1));auto p=mem<B>(bytes/2);
    CK(cudaMemcpy(p,src,bytes/2,cudaMemcpyHostToDevice));
    root[1].w[name]={p,type,k,m/2,e};pack(root[1].w[name],bytes/2);
   }else upload(1,root[1]);
   if(!strcmp(name,"output.weight")){
    // GPU 0 supplies the upper half for target and full-vocabulary MTP.
    CK(cudaSetDevice(0));
    auto p=mem<B>(bytes/2);
    CK(cudaMemcpy(p,(B*)src+bytes/2,bytes/2,cudaMemcpyHostToDevice));
    root[0].w[name]={p,type,k,m/2,e};pack(root[0].w[name],bytes/2);
   }
  }else {upload(g,blocks[layer]);if(layer<=40)sizes[layer][name]=bytes;}
 }
 static constexpr int MAXP=512;
 F link[2];int *input[2];
 cudaEvent_t ready[2],taken[2],done[2],hid_ready;
 using Predictions=nano::Predictions;
 Predictions *staging;
 void buffers(){
  for(int i=0;i<2;i++){
   CK(cudaMallocHost(&link[i],MAXP*D*3*sizeof(float)));
   CK(cudaMallocHost(&input[i],(MAXP+2)*sizeof(int)));
   CK(cudaSetDevice(0));CK(cudaEventCreateWithFlags(&ready[i],cudaEventDisableTiming));
   CK(cudaSetDevice(1));CK(cudaEventCreateWithFlags(&taken[i],cudaEventDisableTiming));
   CK(cudaEventCreateWithFlags(&done[i],cudaEventDisableTiming));
  }
  CK(cudaSetDevice(1));CK(cudaEventCreateWithFlags(&hid_ready,cudaEventDisableTiming));
  CK(cudaHostAlloc(&staging,2*sizeof(Predictions),cudaHostAllocPortable));
 }
 // The first half of block j+1 runs during the second half of j.
 // Both devices use a single ordered stream, including recurrent state.
 void prefill(int *tok,int total,int width,bool draft_on){
  NP_CPU(total_time,prefill_total);
  int tile=width==8?8:16;
  if(total<=0||total>=C||width<8||width>MAXP||width%tile||total%tile||
     next<0||next>total||next%tile||(!mtp&&draft_on))throw runtime_error("prefill range");
  note_kv_write(total);
  int mode=fast&&width>=16?927:0;
  if(mode&&width==512&&total-next>=1536)mode|=Card::LargeTile;
  int maxwidth=width;
  for(int offset=next,j=0;offset<total;offset+=width,j++){
   width=min(maxwidth,total-offset);
   int part=j%2;
   if(j>=2)CK(cudaEventSynchronize(taken[part]));
#ifdef NANO_PROFILE
   // The two-slot prefill pipeline has retired all but the newest chunks.
   if(j>=2&&j%8==0)prof::drain();
#endif
   auto *in=input[part];in[0]=offset;memcpy(in+1,tok+offset,(width+1)*4);
   for(int g=0;g<2;g++){
    auto &c=dev[g];CK(cudaSetDevice(g));c.plan=mode;c.n=width;c.start=offset;
    CK(cudaMemcpyAsync(c.pos,in,4,cudaMemcpyHostToDevice,c.s));
    CK(cudaMemcpyAsync(c.tokens,in+1+g,width*4,cudaMemcpyHostToDevice,c.s));
    if(g){
     CK(cudaStreamWaitEvent(c.s,ready[part],0));
     NP_GPU(span,c.id,c.s,pcie_transfer);
     CK(cudaMemcpyAsync(c.streams,link[part],width*D*3*4,cudaMemcpyHostToDevice,c.s));
     if(flash)CK(cudaMemcpyAsync(c.early,cross[part],width*2*D*2,cudaMemcpyHostToDevice,c.s));
     CK(cudaEventRecord(taken[part],c.s));
    }
    c.run_context(4000+mode*2048+width*2+draft_on,[&](){
     if(!g){NP_GPU(span,c.id,c.s,embed); embed<<<dim3(12,width),256,0,c.s>>>(root[0]("token_embd").p,c.tokens,c.streams,3);}
     for(int i=g*20;i<(g+1)*20;i++)c.layer(blocks[i],false,i);
     if(g&&flash){
      c.rms(c.streams,root[1].f("output_norm"),c.hid,D,nullptr,root[1].f("hc_head_read"));
      gather_taps<<<dim3(24,width),256,0,c.s>>>(c.early,c.taps);
      collect_readout<<<dim3(12,width),256,0,c.s>>>(c.hid,c.taps,5,4);
     }
     if(g&&draft_on){
      c.rms(c.streams,root[1].f("output_norm"),c.hid,D,nullptr,root[1].f("hc_head_read"));
      {NP_GPU(span,c.id,c.s,embed); embed<<<dim3(12,width),256,0,c.s>>>(root[1]("token_embd").p,c.tokens,c.emb,1);}
      c.prime(blocks[40],c.hid,c.emb);
     }
    });
    if(!g){
     NP_GPU(span,c.id,c.s,pcie_transfer);
     CK(cudaMemcpyAsync(link[part],c.streams,width*D*3*4,cudaMemcpyDeviceToHost,c.s));
     if(flash)CK(cudaMemcpyAsync(cross[part],c.taps,width*2*D*2,cudaMemcpyDeviceToHost,c.s));
     CK(cudaEventRecord(ready[part],c.s));
    }
    // Flash has 128 rows of temporary storage, independent of trunk width.
    if(g&&flash)for(int t=0;t<width;t+=128)
     df.absorb(c.taps+t*5*D,min(128,width-t),offset+t);
    CK(cudaGetLastError());
   }
  }
  CK(cudaStreamSynchronize(dev[1].s));dev[0].plan=dev[1].plan=0;next=total;dp=(draft_on||flash)?total:0;
  NP_STOP(total_time);
  NP_DRAIN();
 }
 void get_token(int token){
  CK(cudaSetDevice(0));auto &c=dev[0];
  CK(cudaMemcpyAsync(c.tokens,&token,4,cudaMemcpyHostToDevice,c.s));
  {NP_GPU(span,c.id,c.s,embed); embed<<<12,256,0,c.s>>>(root[0]("token_embd").p,c.tokens,c.emb,1);}
  CK(cudaMemcpyAsync(embedhost,c.emb,D*4,cudaMemcpyDeviceToHost,c.s));
  CK(cudaStreamSynchronize(c.s));CK(cudaSetDevice(1));
  CK(cudaMemcpyAsync(dev[1].emb,embedhost,D*4,cudaMemcpyHostToDevice,dev[1].s));
 }
 void propose(int last_id,int width,int *out){
  if(!flash||dp+last!=next||width<1||width>7||last_id<0||last_id>=V)throw runtime_error("block readout position mismatch");
  CK(cudaSetDevice(1));
  if(last){df.absorb(dev[1].taps,last,dp);dp+=last;}
  get_token(last_id);
  CK(cudaMemcpyAsync(df.seq,&last_id,4,cudaMemcpyHostToDevice,df.s));
  df.propose(dev[1].emb,root[1]("output"),dp,width);
  CK(cudaMemcpyAsync(out,df.seq+1,width*4,cudaMemcpyDeviceToHost,df.s));
  CK(cudaGetLastError());CK(cudaStreamSynchronize(df.s));
 }
 void prepare(){
  buffers();
  if(flash){
   CK(cudaSetDevice(0));dev[0].taps=mem<bf>(MAXP*2*D);
   CK(cudaSetDevice(1));dev[1].taps=mem<bf>(MAXP*5*D);dev[1].early=mem<bf>(MAXP*2*D);
   for(auto &ptr:cross)CK(cudaMallocHost(&ptr,MAXP*2*D*sizeof(bf)));
   CK(cudaMallocHost(&embedhost,D*4));
   df.init(dev[1].s);
   get_token(999);
   mask_init<<<12,256,0,dev[1].s>>>(dev[1].emb,df.mask);
  }
  CK(cudaMallocHost(&host,8*D*3*sizeof(float)));
  for(int i=0;i<40+mtp;i++){
   auto &l=blocks[i];CK(cudaSetDevice(i/20>0?1:0));
   if(l.w.count("ssm_a.weight")){
    l.st=mem<float>(STATE);l.back=mem<float>((flash?7:1)*STATE);
    CK(cudaMemset(l.st,0,STATE*4));
   }else l.allocate_kv(C);
  }
  prev=mem<float>(D);seq=mem<float>(8*D);prepare_mirrors();
 }
 // A single, process-local, exact prefix. KV before the checkpoint is
 // immutable during generation. Recurrent layers need a separate snapshot.
 F checkpoint[40]={};
 vector<int> key;
 int saved=0;
 bool saved_draft=false;
 void snapshot(bool restore){
  for(int g=0;g<2;g++){
   CK(cudaSetDevice(g));auto stream=dev[g].s;
   for(int i=g*20;i<g*20+20;i++)if(blocks[i].st){
    auto &snap=checkpoint[i];auto live=blocks[i].st;
    if(!snap)snap=mem<float>(STATE);
    CK(cudaMemcpyAsync(restore?live:snap,restore?snap:live,STATE*4,cudaMemcpyDeviceToDevice,stream));
   }
   CK(cudaStreamSynchronize(stream));
  }
 }
 // Save the readout separately from the recurrent checkpoint. On an
 // aligned prompt the final successor is not known until after prediction.
 void remember(){
  CK(cudaSetDevice(1));auto &c=dev[1];int lastrow=c.n-1;c.n=1;
  c.rms(c.streams+lastrow*3*D,root[1].f("output_norm"),prev,D,nullptr,root[1].f("hc_head_read"));
  CK(cudaStreamSynchronize(c.s));
 }
 void recall(){
  CK(cudaSetDevice(1));auto &c=dev[1];
  CK(cudaMemcpyAsync(c.hid,prev,D*4,cudaMemcpyDeviceToDevice,c.s));
 }
 static void validate(int id,float score){
  if(!std::isfinite(score)||id<0||id>=V)throw runtime_error("invalid argmax score or token id");
 }
 void first(bool draft_on,int *out){
  recall();auto &c=dev[1];c.n=1;
  float score;
  if(overlap){
   NP_CPU(output_time,dual_output_target);
   dual_output(c.hid,1,out,&score);
  }else{
   c.predict(root[1]("output"),c.hid,1);
   stage_predictions(c);
   CK(cudaStreamSynchronize(c.s));
   *out=staging[1].ids[0];score=staging[1].vals[0];
  }
  validate(*out,score);
  if(flash)last=0; // the aligned prefix has already supplied every tap
  if(draft_on)dp=next-1;
 }
 void cached(int* tok,int total,int width,bool draft_on,int* hit,bool complete){
  if(flash||width<16||width>MAXP||width%16||total<16||total>=C||total%16||(!mtp&&draft_on))throw runtime_error("invalid cache request");
  // The MTP KV also depends on the immediate successor of the last row.
  int skip=saved&&total>=saved&&saved_draft==draft_on&&equal(key.begin(),key.end(),tok)?saved:0;
  *hit=skip;
  mirrored=false;
  if(skip){
   next=skip;dp=draft_on?skip:0;can_undo=false;
   snapshot(true);
   if(at_end&&draft_on&&(skip<total||!complete)){
    // Replace the dummy successor KV before processing a continuation.
    recall();dp=skip-1;draft(tok+skip,1,nullptr,false);
   }
  }else reset();
  saved=0;
  if(skip!=total){
   prefill(tok,total,width,draft_on);
   remember();snapshot(false);
  }
  at_end=complete;key.assign(tok,tok+total+int(draft_on&&!complete));saved=total;saved_draft=draft_on;
 }
 void reset(){
  mirrored=false;
  saved=0;key.clear();
  next=dp=0;can_undo=false;
  for(int i=0;i<40;i++)if(blocks[i].st){
   CK(cudaSetDevice(i/20));CK(cudaMemsetAsync(blocks[i].st,0,STATE*4,dev[i/20].s));
  }
 }
 void undo(int keep=1){
  NP_CPU(undo_time,undo);
  if(!can_undo||keep<1||keep>=last)throw runtime_error("bad rollback");
  for(int g=0;g<2;g++){
   CK(cudaSetDevice(g));
   for(int i=0;i<40;i++){
    bool mirror=mirrored&&remote(i);
    if((mirror?1-i/20:i/20)!=g)continue;
    auto &l=mirror?twin[i]:blocks[i];
    if(l.st)CK(cudaMemcpyAsync(l.st,l.back+(keep-1)*STATE,STATE*4,cudaMemcpyDeviceToDevice,dev[g].s));
   }
  }
  next-=last-keep;last=keep;can_undo=false;
 }
 template<bool Sample=false>
 void target(int *tok,int count,int outputs,int *result,float *scores,const Sampling *params=nullptr){
  NP_CPU(total_time,target_total);
  if((count>2&&outputs>=2&&!flash)||count>C-next||
     !(count==1||count==2||count==4||count==8)||
     outputs>min(flash?8:2,count)||outputs<0)throw runtime_error("invalid target batch");
  note_kv_write(next+count);
  can_undo=outputs>=2;last=count;
  bool parallel=parallel_ok&&count<=2&&outputs;
  NP_CPU(body_time,target_body);
  if(parallel)concurrent_body(tok,count);
  for(int g=parallel?1:0;g<2;g++){
   if(!parallel){
   auto &c=dev[g];CK(cudaSetDevice(g));c.n=count;c.start=next;
   CK(cudaMemcpyAsync(c.pos,&next,sizeof(int),cudaMemcpyHostToDevice,c.s));
   if(g==0){CK(cudaMemcpyAsync(c.tokens,tok,count*4,cudaMemcpyHostToDevice,c.s));}
   else CK(cudaMemcpyAsync(c.streams,host,count*D*3*4,cudaMemcpyHostToDevice,c.s));
   if(g&&flash)CK(cudaMemcpyAsync(c.early,cross[0],count*2*D*2,cudaMemcpyHostToDevice,c.s));
   c.run_context(count*10+outputs,[&](){
    if(g==0){NP_GPU(span,c.id,c.s,embed); embed<<<dim3(12,count),256,0,c.s>>>(root[0]("token_embd").p,c.tokens,c.streams,3);}
    for(int i=g*20;i<(g+1)*20;i++)c.layer(blocks[i],can_undo,i);
    if(g==1){
     c.rms(c.streams,root[1].f("output_norm"),c.hid,D,nullptr,root[1].f("hc_head_read"));
     if(flash){
      gather_taps<<<dim3(24,count),256,0,c.s>>>(c.early,c.taps);
      collect_readout<<<dim3(12,count),256,0,c.s>>>(c.hid,c.taps,5,4);
     }
    }
   });
   if(g==0)CK(cudaMemcpyAsync(host,c.streams,count*D*3*4,cudaMemcpyDeviceToHost,c.s));
   if(!g&&flash)CK(cudaMemcpyAsync(cross[0],c.taps,count*2*D*2,cudaMemcpyDeviceToHost,c.s));
   if(g&&flash&&!outputs){df.absorb(c.taps,count,next);dp+=count;}
   }
   auto &c=dev[g];
#ifdef NANO_PROFILE
   if(g==1)body_time.stop();
#endif
   if(g==1&&outputs){
    NP_CPU(output_time,dual_output_target);
    if constexpr(Sample){
     const auto &p=*params;
     dual_output_sample(count,outputs,result,scores,p.temperature,p.top_p,p.top_k,p.penalty,
                        p.recent,p.n_recent,tok,p.seed,p.pos);
    }else dual_output(c.hid+(count-outputs)*D,outputs,result,scores);
   }
   else{CK(cudaGetLastError());CK(cudaStreamSynchronize(c.s));}
  }
  next+=count;
  NP_STOP(total_time);
  NP_DRAIN();
 }
 void dual_output_sample(int n,int nout,int *out,float *scores,float temperature,float top_p,
                         int top_k,float rep_penalty,const int *recent,int n_recent,
                         const int *tok,uint64_t seed,uint64_t pos){
  if(n_recent<0||n_recent>128||(n_recent&&!recent))throw runtime_error("invalid sample history");
  SampleHistory history{};
  bool penalize=rep_penalty>1.f&&(n_recent||nout>1);
  if(penalize){
   if(n_recent)copy_n(recent,n_recent,history.ids);
   if(nout>1)copy_n(tok+n-nout+1,nout-1,history.ids+n_recent);
  }
  auto &c=dev[1];
  F hidden=c.hid+(n-nout)*D;
  CK(cudaMemcpyAsync(host,hidden,nout*D*sizeof(float),cudaMemcpyDeviceToHost,c.s));
  CK(cudaEventRecord(hid_ready,c.s));
  // prepare() pins 8*3*D floats. The first 8*D are the hidden relay.
  static_assert(16*sizeof(SampleHalf)<=16*D*sizeof(float));
  auto halves=reinterpret_cast<SampleHalf*>(host+8*D);
  for(int g=1;g>=0;--g){
   auto &card=dev[g];auto stream=card.s;
   int offset=g?0:HalfV;
   if(!g){
    CK(cudaSetDevice(0));CK(cudaStreamWaitEvent(stream,hid_ready,0));
    CK(cudaMemcpyAsync(card.hid,host,nout*D*sizeof(float),cudaMemcpyHostToDevice,stream));
   }
   W w=root[g]("output");w.m=HalfV;
   card.mm(w,g?hidden:card.hid,card.logits,false,0,nout);
   if(penalize)apply_rep_penalty_kernel<<<nout,256,0,stream>>>(
     card.logits,offset,rep_penalty,history,n_recent);
   // Reuse the indexer's sort workspace and the unused half of logits.
   // Preserve all source rows for a possible exact host fallback.
   static_assert(C>=HalfV&&SampleK*sizeof(double)+8*sizeof(SampleHalf)<=4*V*sizeof(float));
   auto partial=reinterpret_cast<double*>(card.logits+4*V);
   auto rows=reinterpret_cast<SampleHalf*>(partial+SampleK);
   for(int r=0;r<nout;r++){
    sample_keys<<<HalfV/256,256,0,stream>>>(card.logits+r*HalfV,card.score,card.order,offset);
    size_t bytes=card.bytes;
    CK(cub::DeviceRadixSort::SortPairsDescending(card.aux,bytes,card.score,card.sorted,
                                                card.order,card.ranks,HalfV,0,32,stream));
    sample_topk_kernel<<<SampleK,SampleK,0,stream>>>(card.sorted,card.ranks,temperature,partial,rows+r);
    sample_finish<<<1,SampleK,0,stream>>>(partial,rows+r);
   }
   CK(cudaMemcpyAsync(halves+8*g,rows,nout*sizeof(SampleHalf),cudaMemcpyDeviceToHost,stream));
   CK(cudaGetLastError());
  }
  CK(cudaStreamSynchronize(dev[0].s));
  CK(cudaSetDevice(1));CK(cudaStreamSynchronize(c.s));
  for(int r=0;r<nout;r++){
   const auto &a=halves[8+r],&b=halves[r];
   if(a.nonfinite||b.nonfinite){scores[r]=NAN;out[r]=0;continue;}
   double peak=max(a.max_logit,b.max_logit);
   double total=a.sum_exp*std::exp((a.max_logit-peak)/temperature)
               +b.sum_exp*std::exp((b.max_logit-peak)/temperature);
   Candidate merged[2*SampleK],chosen;
   int count=merge_sample(a,b,merged);
   double u=u01(seed,pos+r);
   if(!sample_ranked(merged,count,total,temperature,top_p,top_k,u,chosen)){
    vector<float> row(V);
    for(int g=0;g<2;g++){
     CK(cudaSetDevice(g));
     CK(cudaMemcpy(row.data()+(g?0:HalfV),dev[g].logits+r*HalfV,HalfV*sizeof(float),cudaMemcpyDeviceToHost));
    }
    vector<Candidate> ranked(V);
    for(int i=0;i<V;i++)ranked[i]={row[i],i};
    if(top_k>0&&top_k<V)partial_sort(ranked.begin(),ranked.begin()+top_k,ranked.end(),higher);
    else sort(ranked.begin(),ranked.end(),higher);
    sample_ranked(ranked.data(),V,total,temperature,top_p,top_k,u,chosen);
   }
   out[r]=chosen.id;scores[r]=chosen.val;
  }
 }
 void stage_predictions(Card &c){
  CK(cudaMemcpyAsync(staging+c.id,c.pred,sizeof(Predictions),cudaMemcpyDeviceToHost,c.s));
 }
 static constexpr int ProbeRows=4096;
 bool tail_graph[2]={};
 // Keep the seq/seq+D graph keys even if QALT_FULL_DRAFT changes at runtime.
 void check_draft_graph(int key,bool skip){
  bool &tail=tail_graph[key-2502];
  if(tail==skip)return;
  auto &graphs=dev[1].graphs;
  auto it=graphs.find(key);
  if(it!=graphs.end()){CK(cudaGraphExecDestroy(it->second));graphs.erase(it);}
  tail=skip;
 }
 template<bool Draft=false>
 void dual_output(F hidden,int outputs,int *result,float *scores,const Candidate *probe=nullptr){
  auto &c=dev[1];auto &other=dev[0];
  CK(cudaMemcpyAsync(host,hidden,outputs*D*sizeof(float),cudaMemcpyDeviceToHost,c.s));
  CK(cudaEventRecord(hid_ready,c.s));
  W w=root[1]("output"),upper=root[0]("output");w.m=V/2;
  // Reserve keys 2500..2504 for fixed addresses. Card::run handles
  // QALT_NO_GRAPH and lending invalidates both cards' graph caches.
  int key=0;
  if(w.t==8&&upper.t==8&&w.k==D&&upper.k==D){
   if(outputs==1){
    if(hidden==c.hid)key=2500;
    else if(hidden==c.hid+D)key=2501;
    else if(hidden==seq){key=2502;check_draft_graph(key,probe!=nullptr);}
    else if(seq&&hidden==seq+D){key=2503;check_draft_graph(key,probe!=nullptr);}
   }else if(outputs==2&&hidden==c.hid)key=2504;
  }
  if constexpr(Draft){
   if(probe){
    w.p+=size_t(ProbeRows)*(D/256*272); // same packed Q8 pitch as vocab_argmax_part
    w.m-=ProbeRows;
   }
  }
  auto lower_half=[&](){c.predict(w,hidden,outputs);stage_predictions(c);};
  if(key)c.run(key,lower_half);else lower_half();
  CK(cudaSetDevice(0));CK(cudaStreamWaitEvent(other.s,hid_ready,0));
  auto upper_half=[&](){
   NP_GPU(upload,0,other.s,dual_out_gpu0_h2d);
   CK(cudaMemcpyAsync(other.hid,host,outputs*D*sizeof(float),cudaMemcpyHostToDevice,other.s));
   NP_STOP(upload);
   other.predict(upper,other.hid,outputs);
   stage_predictions(other);
  };
  if(key)other.run(2500+outputs,upper_half);else upper_half();
  CK(cudaGetLastError());CK(cudaStreamSynchronize(other.s));
  CK(cudaSetDevice(1));CK(cudaStreamSynchronize(c.s));
  for(int j=0;j<outputs;j++){
   result[j]=staging[1].ids[j];scores[j]=staging[1].vals[j];
   if constexpr(Draft){
    if(probe){
     result[j]+=ProbeRows;
     if(probe->val>=scores[j]){result[j]=probe->id;scores[j]=probe->val;}
    }
   }
   if(staging[0].vals[j]>scores[j]){
    scores[j]=staging[0].vals[j];result[j]=staging[0].ids[j]+V/2;
   }
   validate(result[j],scores[j]);
  }
 }
 // After target rows [p...p+n-1] are committed, advance the head with their
 // respective successor tokens. Its KV position is shifted one from the trunk.
 void draft(int *successors,int n,int *out,bool logits){
  NP_CPU(total_time,draft_total);
  if(!mtp||dp+n!=next||!(n==1||n==2||n==4||n==8))throw runtime_error("draft and target out of sync");
  CK(cudaSetDevice(1));auto &c=dev[1];c.n=n;c.start=dp;
  CK(cudaMemcpyAsync(c.tokens,successors,4*n,cudaMemcpyHostToDevice,c.s));
  CK(cudaMemcpyAsync(c.pos,&dp,4,cudaMemcpyHostToDevice,c.s));
  bool full=logits&&overlap&&!getenv("QALT_DRAFT_65K");
  F hidden=seq+(n-1)*D;
  c.run_context(logits?(full?101:102)+n*10:2400+n,[&](){
   {NP_GPU(span,c.id,c.s,embed); embed<<<dim3(12,n),256,0,c.s>>>(root[1]("token_embd").p,c.tokens,c.emb,1);}
   if(!logits){c.prime(blocks[40],c.hid,c.emb);return;}
   c.head(blocks[40],c.hid,c.emb,seq);
   if(!full){W v=root[1]("output");v.m=65536;c.predict(v,hidden,1);}
  },logits);
  if(full){
   // A quick proposal only. The target always verifies the
   // proposed token over the entire vocabulary before committing it.
   // Keep this graph separate from both full and 65K draft graphs.
   W v=root[1]("output");
   Candidate probe;
   bool probed=false;
   if(v.t==8&&v.k==D&&v.m>=ProbeRows&&!getenv("QALT_FULL_DRAFT")){
    v.m=ProbeRows;
    c.run(2700+n,[&](){c.predict(v,hidden,1);stage_predictions(c);});
    CK(cudaStreamSynchronize(c.s));
    const float peak=staging[1].vals[0];
    // Empirical logit threshold for Nano, not a probability.
    if(isfinite(peak)&&peak>=27.f){
     *out=staging[1].ids[0];validate(*out,peak);
     dp+=n;
     return;
    }
    probe={peak,staging[1].ids[0]};probed=true;
   }
   float score;
   NP_CPU(output_time,dual_output_draft);
   dual_output<true>(hidden,1,out,&score,probed?&probe:nullptr);
  }else{
   if(logits)stage_predictions(c);
   CK(cudaGetLastError());CK(cudaStreamSynchronize(c.s));
   if(logits){*out=staging[1].ids[0];validate(*out,staging[1].vals[0]);}
  }
  dp+=n;
  NP_STOP(total_time);
  NP_DRAIN();
 }
};
static Engine engine;
#ifdef NANO_PROFILE
// Call between engine operations. Negative status means a CUDA or buffer error.
extern "C" {
int profile_config_nano(int enabled,int telemetry){
 try{prof::configure(enabled!=0,telemetry!=0);return 0;}catch(...){return -1;}
}
int profile_reset_nano(){
 try{prof::drain(true);prof::data={};return 0;}catch(...){return -1;}
}
int profile_dump_nano(char *buf,int cap){
 if(!buf||cap<=0)return -1;
 try{
  prof::drain(true);
  int recurrent=0,mqa=0;
  for(int i=0;i<40;i++)if(engine.selected[i]){
   if(engine.blocks[i].st)++recurrent;else ++mqa;
  }
  auto json=prof::summary(engine.mirror_window,engine.mirrored&&engine.localKV,recurrent,mqa);
  if(json.size()>=size_t(cap))return -2;
  memcpy(buf,json.c_str(),json.size()+1);
  return int(json.size());
 }catch(...){return -1;}
}
} // extern "C"
#endif
static string error;
#define SAFE(...) try { __VA_ARGS__; return nullptr; }catch(const exception &x){error=x.what();return error.c_str();}
extern "C" const char *open_nano(int mtp){SAFE(engine.overlap=(mtp!=2&&!getenv("QALT_SERIAL"));engine.flash=(mtp==2);engine.mtp=(mtp==1);for(int i=0;i<2;i++)engine.dev[i].init(i))}
extern "C" const char *load_nano(int il,const char *name,int t,int k,int m,int e,void *src,size_t bytes){SAFE(engine.put(il,name,t,k,m,e,src,bytes))}
extern "C" const char *lend_nano(int mib,size_t *available,size_t *lent){SAFE(engine.change_loan(mib,available,lent))}
extern "C" const char *ready_nano(){SAFE(engine.prepare())}
extern "C" const char *pre_nano(int *p,int n,int size,int mtp){SAFE(engine.prefill(p,n,size,mtp))}
extern "C" const char *fast_nano(int enabled){SAFE(engine.fast=enabled;for(auto &c:engine.dev)c.fast_decode=enabled;engine.saved=0)}
extern "C" const char *prefix_nano(int *p,int n,int width,int mtp,int *hit,int cache,int *out){
 SAFE(if(cache)engine.cached(p,n,width,mtp,hit,out!=nullptr);
      else{engine.prefill(p,n,width,mtp);if(out)engine.remember();}
      if(out)engine.first(mtp,out))
}
extern "C" void reserve_nano(int limit){engine.high_water=limit>0?limit:C;}
extern "C" const char *reset_nano(){SAFE(engine.reset())}
extern "C" const char *undo_nano(){SAFE(engine.undo())}
extern "C" const char *step_nano(int *tok,int n,int nout,int *out,float *scores){SAFE(engine.target(tok,n,nout,out,scores))}
extern "C" const char *step_sample_nano(int *tok,int n,int nout,int *out,float *scores,
 float temperature,float top_p,int top_k,float rep_penalty,const int *recent,int n_recent,
 unsigned long long seed,unsigned long long pos){
 if(temperature<=0.f||!nout)return step_nano(tok,n,nout,out,scores);
 Sampling params{temperature,top_p,top_k,rep_penalty,recent,n_recent,seed,pos};
 SAFE(engine.target<true>(tok,n,nout,out,scores,&params))
}
extern "C" const char *prefix_sample_nano(int *p,int n,int width,int mtp,int *hit,int cache,
 int *out,float *score,float temperature,float top_p,int top_k,float rep_penalty,
 const int *recent,int n_recent,unsigned long long seed,unsigned long long pos){
 if(temperature<=0.f||!out){
  const char *err=prefix_nano(p,n,width,mtp,hit,cache,out);
  if(!err&&out)*score=engine.staging[engine.overlap&&*out>=HalfV?0:1].vals[0];
  return err;
 }
 SAFE(if(cache)engine.cached(p,n,width,mtp,hit,true);
      else{engine.prefill(p,n,width,mtp);engine.remember();}
      engine.recall();engine.dev[1].n=1;
      engine.dual_output_sample(1,1,out,score,temperature,top_p,top_k,rep_penalty,
                                recent,n_recent,nullptr,seed,pos);
      if(engine.flash)engine.last=0;
      if(mtp)engine.dp=engine.next-1)
}
extern "C" const char *draft_nano(int *tok,int n,int *out,int final){SAFE(engine.draft(tok,n,out,final))}
}
namespace nano {
extern "C" const char *loadflash_nano(const char *name,void *src,size_t bytes){SAFE(engine.df.load(name,src,bytes))}
extern "C" const char *block_nano(int token,int width,int *out){SAFE(engine.propose(token,width,out))}
extern "C" const char *keep_nano(int keep){SAFE(engine.undo(keep))}
}
