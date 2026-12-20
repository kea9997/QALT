// SM86 prefill. W8 blocks contain 256 signed bytes followed by 8 fp16 scales.
// Both operands visit k in the same permutation: lane*8 + (0,1), (2,3),
// (4,5), (6,7). A = tokens, B = output channels. Accumulate in FP32.
__device__ __forceinline__ void m16(float *d,uint2 a,uint2 b,unsigned x,unsigned y){
 asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
  :"+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]):"r"(a.x),"r"(b.x),"r"(a.y),"r"(b.y),"r"(x),"r"(y));
}
__device__ __forceinline__ uint2 cvt4(float4 v){
 return make_uint2(h2bits(__floats2half2_rn(v.x,v.y)),h2bits(__floats2half2_rn(v.z,v.w)));
}
__global__ void act16(const float* __restrict__ a,uint4 *dest){
 int i=blockIdx.x*256+threadIdx.x;
 uint2 x=cvt4(((const float4*)a)[2*i]),y=cvt4(((const float4*)a)[2*i+1]);
 dest[i]=make_uint4(x.x,x.y,y.x,y.y);
}
__global__ void act_bf16(const float* __restrict__ a,__nv_bfloat16 *dest){
 int i=blockIdx.x*256+threadIdx.x;
 float4 v=reinterpret_cast<const float4*>(a)[i];
 auto p=reinterpret_cast<__nv_bfloat162*>(dest)+2*i;
 p[0]=__floats2bfloat162_rn(v.x,v.y);
 p[1]=__floats2bfloat162_rn(v.z,v.w);
}
// Convert four signed bytes to scaled half2 pairs without scalar int->float.
// 0x6400 is half(1024), 0x6480 is half(1152).
__device__ __forceinline__ uint2 cvtq(unsigned q,half2 s){
 q^=0x80808080u;
 half2 x=bits2h(__byte_perm(q,0x64646464,0x4140));
 half2 y=bits2h(__byte_perm(q,0x64646464,0x4342));
 return make_uint2(h2bits(__hmul2(__hsub2(x,bits2h(0x64806480)),s)),
                   h2bits(__hmul2(__hsub2(y,bits2h(0x64806480)),s)));
}
template<int NT,int NW> __global__ void dense8(const B* __restrict__ w,const uint4* __restrict__ x,F out,int k,int m,bool relu){
 int lane=threadIdx.x,warp=threadIdx.y,h=lane/4,l=lane&3;
 int row=blockIdx.x*8+h,first=blockIdx.y*16*NT;
 float d[NT][4]={};
 w+=size_t(row)*(k/256*272);
 for(int j=warp;j<k/32;j+=NW){
  const B *p=w+(j/8)*272;
  uint2 q=((const uint2*)p)[(j%8)*4+l];
  half2 s=__half2half2(((const half*)(p+256))[j%8]);
  uint2 a=cvtq(q.x,s),b=cvtq(q.y,s);
  #pragma unroll
  for(int t=0;t<NT;t++){
   const uint4 *src=x+((first+t*16+h)*(k/8)+j*4+l);
   uint4 u=*src,v=src[k];
   m16(d[t],{u.x,u.y},{v.x,v.y},a.x,a.y);
   m16(d[t],{u.z,u.w},{v.z,v.w},b.x,b.y);
  }
 }
 __shared__ float4 sums[NW][NT][32];
 #pragma unroll
 for(int t=0;t<NT;t++)sums[warp][t][lane]=make_float4(d[t][0],d[t][1],d[t][2],d[t][3]);
 __syncthreads();
 if(warp<NT){
  float4 z=sums[0][warp][lane];
  #pragma unroll
  for(int i=1;i<NW;i++){float4 v=sums[i][warp][lane];z.x+=v.x;z.y+=v.y;z.z+=v.z;z.w+=v.w;}
  float *r=out+(first+16*warp+h)*m+blockIdx.x*8+2*l;
  *(float2*)r=relu?make_float2(act(z.x),act(z.y)):make_float2(z.x,z.y);
  *(float2*)(r+8*m)=relu?make_float2(act(z.z),act(z.w)):make_float2(z.z,z.w);
 }
}
// One warp owns eight channels for all 16*NT tokens. Pipeline two 32-wide
// activation slices, each loaded just once across the NW output warps.
template<int NT,int NW> __global__ void dense8_tiled(const B* __restrict__ w,
 const uint4* __restrict__ x,F out,int k,int m,bool relu){
 __shared__ uint4 tile[2][NT*64];
 int lane=threadIdx.x,warp=threadIdx.y,h=lane/4,l=lane%4,tid=32*warp+lane;
 int col=(blockIdx.x*NW+warp)*8,first=blockIdx.y*NT*16;
 w+=size_t(col+h)*(k/256*272);
 float d[NT][4]={};
 auto stage=[&](int j){
  #pragma unroll
  for(int i=tid;i<NT*64;i+=NW*32){
   auto src=x+(first+i/4)*(k/8)+j*4+i%4;
   unsigned dest=__cvta_generic_to_shared(&tile[j&1][i]);
   asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(dest),"l"(src):"memory");
  }
  asm volatile("cp.async.commit_group;":::"memory");
 };
 stage(0);
 for(int j=0;j<k/32;j++){
  const B *p=w+(j/8)*272;
  uint2 q=reinterpret_cast<const uint2*>(p)[(j%8)*4+l];
  half2 s=__half2half2(reinterpret_cast<const half*>(p+256)[j%8]);
  asm volatile("cp.async.wait_group 0;":::"memory");
  __syncthreads(); // also releases the previous slice for reuse
  if(j+1<k/32)stage(j+1);
  uint2 a=cvtq(q.x,s),b=cvtq(q.y,s);
  #pragma unroll
  for(int t=0;t<NT;t++){
   uint4 u=tile[j&1][64*t+lane],v=tile[j&1][64*t+32+lane];
   m16(d[t],{u.x,u.y},{v.x,v.y},a.x,a.y);
   m16(d[t],{u.z,u.w},{v.z,v.w},b.x,b.y);
  }
 }
 #pragma unroll
 for(int t=0;t<NT;t++){
  F r=out+(first+16*t+h)*m+col+2*l;
  float *z=d[t];
  *(float2*)r=relu?make_float2(act(z[0]),act(z[1])):make_float2(z[0],z[1]);
  *(float2*)(r+8*m)=relu?make_float2(act(z[2]),act(z[3])):make_float2(z[2],z[3]);
 }
}
// Run-length pack sorted top-10 assignments into tiles. Each (token,slot)
// remains a distinct destination; reduction order after the FFN is unchanged.
struct Jobs{int first,len,expert;};
// jobs[0].len counts all tiles. Keep each expert's tail next to its full tiles.
__global__ void batch_jobs(const int *ids,const int* perm,Jobs* jobs,int n,int tile){
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Scan::TempStorage tmp;
 __shared__ int begin[512],end[512];
 int t=threadIdx.x;
 begin[t]=begin[t+256]=end[t]=end[t+256]=0;
 __syncthreads();
 for(int i=t;i<n;i+=256){
  int e=ids[perm[i]];
  if(!i||ids[perm[i-1]]!=e)begin[e]=i;
  if(i+1==n||ids[perm[i+1]]!=e)end[e]=i+1;
 }
 __syncthreads();
 int sizes[2],offsets[2],total;
 #pragma unroll
 for(int j=0;j<2;j++){
  int e=t*2+j,len=end[e]-begin[e];
  sizes[j]=(len+tile-1)/tile;
 }
 Scan(tmp).ExclusiveSum(sizes,offsets,total);
 if(!t)jobs[0]={0,total,0};
 #pragma unroll
 for(int j=0;j<2;j++){
  int e=t*2+j,out=1+offsets[j];
  for(int i=begin[e];i<end[e];i+=tile)
   jobs[out++]={i,min(tile,end[e]-i),e};
 }
}
template<int T,int N> __device__ __forceinline__ void multi(const B* w,const float* x,F y,int k,int m,int pitch,int* perm,Jobs job,int cols,bool relu){
 const int row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x;
 w+=(size_t(job.expert)*m+row)*pitch;
 int z[N],off[N];float d[N]={};
 #pragma unroll
 for(int t=0;t<N;t++){z[t]=perm[job.first+min(t,job.len-1)];off[t]=(cols==1?z[t]/10:z[t])*k;}
 for(int j=lane*8;j<k;j+=256){
  float a[8];compact<T>(w,j,a);
  #pragma unroll
  for(int t=0;t<N;t++){
   const float4 *src=(const float4*)(x+off[t]+j);float4 b=src[0],c=src[1];
   d[t]+=a[0]*b.x;d[t]+=a[1]*b.y;d[t]+=a[2]*b.z;d[t]+=a[3]*b.w;
   d[t]+=a[4]*c.x;d[t]+=a[5]*c.y;d[t]+=a[6]*c.z;d[t]+=a[7]*c.w;
  }
 }
 #pragma unroll
 for(int t=0;t<N;t++){
  float v=ws(d[t]);if(!lane&&t<job.len)y[z[t]*m+row]=relu?act(v):v;
 }
}
template<int T> __global__ void grouped(const B* __restrict__ w,const float* __restrict__ x,F y,int k,int m,int pitch,int* perm,Jobs* jobs,int cols,bool relu){
 if(blockIdx.y>=jobs[0].len)return;
 Jobs job=jobs[blockIdx.y+1];
 #define DO(L) multi<T,L>(w,x,y,k,m,pitch,perm,job,cols,relu)
 if(job.len==1)DO(1);else if(job.len==2)DO(2);else if(job.len<=4)DO(4);else DO(8);
 #undef DO
}
