// Frozen Wave 3 kernels for test_wave4.cu only. Keep the reference
// separate so a change to compact(), the job layout or the radix passes
// cannot silently change both sides of a comparison.
namespace nano::wave4::ref {
template<int T>__device__ __forceinline__ void compact(const B* w,int k,float *v){
 if constexpr(T==18||T==21){
  const B*b=w+(k>>8)*(T==18?98:110);int l=(k>>3)&31;int g=l>>2;
  int signs;float scale;unsigned aa,bb;
  if constexpr(T==18){
   unsigned meta=tc::u16(b+66+4*g)|(tc::u16(b+68+4*g)<<16);
   signs=(meta>>(7*(l&3)))&127;signs|=(__popc(signs)&1)<<7;
   scale=tc::f16(tc::u16(b))*(float(meta>>28)+.5f)*.5f;
   aa=__ldg(tc::iq3xxs_grid+b[2+2*l]);bb=__ldg(tc::iq3xxs_grid+b[3+2*l]);
  }else{
   signs=b[74+l];unsigned high=b[66+g]>>(2*(l&3));
   scale=tc::f16(tc::u16(b))*(1+2*((b[106+g/2]>>(4*(g%2)))&15));
   aa=__ldg(qalt::iq3s_grid+b[2+2*l]+256*(high&1));bb=__ldg(qalt::iq3s_grid+b[3+2*l]+128*(high&2));
  }
  #pragma unroll
  for(int j=0;j<8;j++){
   unsigned q=((j<4?aa:bb)>>(8*(j&3)))&255;
   float signscale=__uint_as_float(__float_as_uint(scale)^((signs<<(31-j))&0x80000000u));
   v[j]=signscale*float(q);
  }
 }else if constexpr(T==8){
  const B *b=w+(k>>8)*272;int offset=k&255;
  uint2 u=*(const uint2*)(b+offset);
  float scale=tc::f16(tc::u16(b+256+2*(offset/32)));
  #pragma unroll
  for(int j=0;j<8;j++)v[j]=scale*(signed char)((j<4?u.x:u.y)>>(8*(j&3)));
 }else unpack<T>(w,k,v);
}
// Each pair of assignments to the same expert shares a weight decode.
template<int T> __global__ void together(const B* __restrict__ w,const float* __restrict__ x,F y,int k,int m,int pitch,const PairList* desc,int cols,bool relu){
 int row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x,g=blockIdx.y;
 if(g>=desc->count||row>=m)return;
 PairJob job=desc->jobs[g];
 int expert=job.expert,z=job.slot0;
 bool both=job.slot1>=0;
 int next=both?job.slot1:z;
 w+=(size_t(expert)*m+row)*pitch;
 auto p=x+(cols==1?z/10:z)*k;
 auto q=x+(cols==1?next/10:next)*k;
 float v=0,b=0;
 for(int j=lane*8;j<k;j+=256){
  float a[8];compact<T>(w,j,a);
  alignas(16) float u[8],r[8];
  #pragma unroll
  for(int t=0;t<2;t++){
   ((float4*)u)[t]=((const float4*)(p+j))[t];
   if(both)((float4*)r)[t]=((const float4*)(q+j))[t];
  }
  #pragma unroll
  for(int t=0;t<8;t++){v+=a[t]*u[t];if(both)b+=a[t]*r[t];}
 }
 v=ws(v);if(!lane)y[z*m+row]=relu?act(v):v;
 if(both){b=ws(b);if(!lane)y[next*m+row]=relu?act(b):b;}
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
  for(int t=0;t<N;t++){
   alignas(16) float u[8];
   reinterpret_cast<float4*>(u)[0]=*(const float4*)(x+t*k+j);
   reinterpret_cast<float4*>(u)[1]=*(const float4*)(x+t*k+j+4);
   #pragma unroll
   for(int b=0;b<8;b++)v[t]+=a[b]*u[b];
  }
 }
 #pragma unroll
 for(int t=0;t<N;t++){float a=ws(v[t]);if(!lane)y[t*m+row]=relu?act(a):a;}
}
template<int N,int K_MATS>
__global__ void gemv8_fused(Projections<K_MATS> group,const float* __restrict__ x){
 int lane=threadIdx.x,warp=threadIdx.y,row=4*blockIdx.x+warp;
 Projection proj=group.mat[0];
 #pragma unroll
 for(int i=1;i<K_MATS;i++){
  if(row>=proj.w.m){row-=proj.w.m;proj=group.mat[i];}
 }
 const B* w=proj.w.p+size_t(row)*(D/256*272);
 __shared__ float4 input[N][D/4];
 #pragma unroll
 for(int t=0;t<N;t++){
  for(int j=warp*32+lane;j<D/4;j+=128)input[t][j]=reinterpret_cast<const float4*>(x+t*D)[j];
 }
 __syncthreads();
 if(row>=proj.w.m)return;
 float v[N]={};
 #pragma unroll 2
 for(int j=lane*8;j<D;j+=256){
  float a[8];compact<8>(w,j,a);
  #pragma unroll
  for(int t=0;t<N;t++){
   float4 lo=input[t][j/4],hi=input[t][j/4+1];
   float u[8]={lo.x,lo.y,lo.z,lo.w,hi.x,hi.y,hi.z,hi.w};
   #pragma unroll
   for(int b=0;b<8;b++)v[t]+=a[b]*u[b];
  }
 }
 #pragma unroll
 for(int t=0;t<N;t++){
  float sum=ws(v[t]);
  if(!lane)proj.y[t*proj.w.m+row]=sum;
 }
}
__global__ void batch_jobs(int *ids,int* perm,Jobs* jobs,int n,int tile){
 __shared__ int base[512],used;
 int t=threadIdx.x;
 if(!t)used=0;
 for(int i=t;i<n;i+=256)if(!i||ids[perm[i-1]]!=ids[perm[i]])base[ids[perm[i]]]=i;
 __syncthreads();
 for(int i=t;i<n;i+=256){
  int e=ids[perm[i]];
  if((i-base[e])%tile==0){
   int a=1;while(a<tile&&i+a<n&&ids[perm[i+a]]==e)a++;
   int index=atomicAdd(&used,1);jobs[1+index]={i,a,e};
  }
 }
 __syncthreads();if(!t)jobs[0].len=used;
}
// Each warp visits sixteen rows, one 32-wide quantization group at a time.
// Fold signs into IEEE sign bits before applying the fp16 scale.
__device__ __forceinline__ uint2 mag4(unsigned q,int signs,half2 s){
 unsigned a=__byte_perm(q,0x64646464,0x4140),b=__byte_perm(q,0x64646464,0x4342);
 unsigned ma=((signs&1)<<15)|((signs&2u)<<30);
 unsigned mb=((signs&4)<<13)|((signs&8u)<<28);
 return make_uint2(h2bits(__hmul2(__hsub2(bits2h(a),bits2h(0x64006400)),s))^ma,
                   h2bits(__hmul2(__hsub2(bits2h(b),bits2h(0x64006400)),s))^mb);
}
template<int T> __device__ __forceinline__ uint4 iqhalf(const B* b,int g,int l){
 unsigned signs,aa,bb;float scale;
 unsigned short pair=tc::u16(b+2+2*(g*4+l));
 if constexpr(T==18){
  unsigned meta=tc::u16(b+66+4*g)|(tc::u16(b+68+4*g)<<16);
  signs=(meta>>(7*l))&127;signs|=(__popc(signs)&1)<<7;
  scale=tc::f16(tc::u16(b))*(float(meta>>28)+.5f)*.5f;
  aa=__ldg(tc::iq3xxs_grid+(pair&255));bb=__ldg(tc::iq3xxs_grid+(pair>>8));
 }else{
  signs=b[74+4*g+l];unsigned high=b[66+g]>>(2*l);
  scale=tc::f16(tc::u16(b))*(1+2*((b[106+g/2]>>(4*(g%2)))&15));
  aa=__ldg(qalt::iq3s_grid+(pair&255)+256*(high&1));bb=__ldg(qalt::iq3s_grid+(pair>>8)+128*(high&2));
 }
 half2 s=__float2half2_rn(scale);
 uint2 a=mag4(aa,signs,s),c=mag4(bb,signs>>4,s);
 return make_uint4(a.x,a.y,c.x,c.y);
}
template<bool OutHalf> using IQOutput=std::conditional_t<OutHalf,half,float>;
template<bool OutHalf> __device__ __forceinline__ IQOutput<OutHalf> iq_result(float v,bool relu){
 float z=relu?act(v):v;
 if constexpr(OutHalf)return __float2half_rn(z);
 else return z;
}
template<int T,bool Wide,bool OutHalf=false>__global__ void iqmma(const B* __restrict__ w,const uint4* __restrict__ x,IQOutput<OutHalf>* y,int k,int m,int pitch,int *perm,Jobs* jobs,int cols,bool relu){
 int g=blockIdx.y;
 if(g>=jobs[0].len)return;
 Jobs job=jobs[g+1];
 int h=threadIdx.x/4,l=threadIdx.x%4,r=(blockIdx.x*4+threadIdx.y)*16;
 w+=(size_t(job.expert)*m+r+h)*pitch;
 int idx=perm[job.first+min(h,job.len-1)];
 int alt=perm[job.first+min(h+8,job.len-1)];
 auto x2=x+(cols==1?alt/10:alt)*(k/8)+l;
 float d2[4]={};
 x+=(cols==1?idx/10:idx)*(k/8)+l;
 float d[4]={};
 for(int j=0;j<k/256;j++,w+=T==18?98:110,x+=32){
  #pragma unroll 4
  for(int t=0;t<8;t++){
   uint4 a=iqhalf<T>(w,t,l),b=iqhalf<T>(w+8*pitch,t,l),v=x[t*4];
   m16(d,{a.x,a.y},{b.x,b.y},v.x,v.y);
   m16(d,{a.z,a.w},{b.z,b.w},v.z,v.w);
   if constexpr(Wide)if(job.len>8){
    uint4 q=x2[32*j+4*t];
    m16(d2,{a.x,a.y},{b.x,b.y},q.x,q.y);
    m16(d2,{a.z,a.w},{b.z,b.w},q.z,q.w);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<2;i++)if(2*l+i<job.len){
  int pos=perm[job.first+2*l+i]*m+r+h;
  y[pos]=iq_result<OutHalf>(d[i],relu);y[pos+8]=iq_result<OutHalf>(d[i+2],relu);
 }
 if constexpr(Wide){
  #pragma unroll
  for(int i=0;i<2;i++)if(8+2*l+i<job.len){
   int pos=perm[job.first+8+2*l+i]*m+r+h;
   y[pos]=iq_result<OutHalf>(d2[i],relu);y[pos+8]=iq_result<OutHalf>(d2[i+2],relu);
  }
 }
}
template<int N>
__global__ void index_decode(const uint2* __restrict__ keys,const float* __restrict__ q,
                             const float* __restrict__ w,F scores,const int* pos,int offset,int stride){
 int i=blockIdx.x*4+threadIdx.y,a=threadIdx.x;
 int base=*pos+offset;
 if(i>=base+N)return;
 float4 k=widen_key(keys[i*32+a]);
 #pragma unroll
 for(int t=0;t<N;t++){
  float v=0;
  #pragma unroll
  for(int h=0;h<4;h++){
   const float *p=q+t*512+h*128+a;
   float z=dot4(k,make_float4(p[0],p[32],p[64],p[96]));
   v+=fmaxf(0.f,ws(z))*w[t*4+h];
  }
  if(!a&&i<=base+t)scores[t*stride+i]=v;
 }
}

constexpr int DecodeBlocks=64;
struct DecodeSelection {
 unsigned prefix;
 int need;
 int hist[DecodeBlocks][256];
 unsigned offsets[DecodeBlocks*8];
 int winners[2048];
};
__global__ void decode_histogram(const float* scores,DecodeSelection* work,const int* pos,
                                 int offset,int stride,int shift){
 int t=blockIdx.y,i=threadIdx.x,count=*pos+offset+t+1;
 auto &row=work[t];
 unsigned prefix=shift==24?0:row.prefix;
 unsigned mask=~(0xffffffffu>>(24-shift));
 __shared__ int bins[256];
 bins[i]=0;
 __syncthreads();
 for(int j=blockIdx.x*256+i;j<count;j+=256*DecodeBlocks){
  unsigned key=score_key(scores[t*stride+j]);
  if((key&mask)==prefix){
   int digit=(key>>shift)&255;
   unsigned peers=__match_any_sync(__activemask(),digit);
   if((i&31)==__ffs(peers)-1)atomicAdd(&bins[digit],__popc(peers));
  }
 }
 __syncthreads();
 row.hist[blockIdx.x][i]=bins[i];
}
__global__ void decode_threshold(DecodeSelection* work,int shift){
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Scan::TempStorage tmp;
 auto &row=work[blockIdx.x];
 int digit=255-threadIdx.x,total=0,before;
 int need=shift==24?2048:row.need;
 unsigned prefix=shift==24?0:row.prefix;
 #pragma unroll 8
 for(int b=0;b<DecodeBlocks;b++)total+=row.hist[b][digit];
 __syncthreads();
 Scan(tmp).ExclusiveSum(total,before);
 if(before<need&&before+total>=need){
  row.prefix=prefix|(unsigned(digit)<<shift);
  row.need=need-before;
 }
}
// Each warp owns a contiguous interval. There are at most 2047 strictly
// greater keys, so the low 12 bits and high 20 bits can be scanned together.
template<bool Scatter>
__global__ void decode_compact(const float* scores,DecodeSelection* work,const int* pos,
                               int offset,int stride){
 int t=blockIdx.y,lane=threadIdx.x%32,warp=blockIdx.x*8+threadIdx.x/32;
 int span=stride/(8*DecodeBlocks),start=warp*span,end=min(start+span,*pos+offset+t+1);
 auto &row=work[t];
 unsigned prefix=row.prefix,rank=Scatter?row.offsets[warp]:0;
 for(int j=start;j<end;j+=32){
  bool valid=j+lane<end;
  unsigned k=valid?score_key(scores[t*stride+j+lane]):0;
  unsigned gt=__ballot_sync(~0u,valid&&k>prefix),eq=__ballot_sync(~0u,valid&&k==prefix);
  if constexpr(Scatter){
   unsigned lower=(1u<<lane)-1;
   if(valid&&k>prefix)row.winners[(rank&4095)+__popc(gt&lower)]=j+lane;
   if(valid&&k==prefix){
    int r=(rank>>12)+__popc(eq&lower);
    if(r<row.need)row.winners[2048-row.need+r]=j+lane;
   }
  }
  rank+=__popc(gt)+(__popc(eq)<<12);
 }
 if(!Scatter&&!lane)row.offsets[warp]=rank;
}
__global__ void decode_offsets(DecodeSelection* work){
 using Scan=cub::BlockScan<unsigned,256>;
 __shared__ typename Scan::TempStorage tmp;
 auto p=work[blockIdx.x].offsets+2*threadIdx.x;
 unsigned x[2]={p[0],p[1]};
 __syncthreads();
 Scan(tmp).ExclusiveSum(x,x);
 p[0]=x[0];p[1]=x[1];
}
__global__ void decode_sort(const float* scores,const DecodeSelection* work,int *ranks,int stride){
 using Sort=cub::BlockRadixSort<unsigned,256,8,int>;
 __shared__ typename Sort::TempStorage tmp;
 unsigned keys[8];int ids[8],t=blockIdx.x;
 #pragma unroll
 for(int j=0;j<8;j++){
  ids[j]=work[t].winners[threadIdx.x*8+j];keys[j]=score_key(scores[t*stride+ids[j]]);
 }
 Sort(tmp).SortDescendingBlockedToStriped(keys,ids);
 #pragma unroll
 for(int j=0;j<8;j++)ranks[t*2048+256*j+threadIdx.x]=ids[j];
}
void select_decode(const float* scores,int* ranks,DecodeSelection* work,const int* pos,
                   int offset,int stride,int rows,cudaStream_t s){
 if(stride<=8192){
  select_long<<<rows,256,0,s>>>(scores,ranks,offset+1,stride,pos);
  return;
 }
 dim3 grid(DecodeBlocks,rows);
 for(int shift=24;shift>=0;shift-=8){
  NP_GPU(detail,int(s==prof::pools[1].stream),s,sel_hist);
  decode_histogram<<<grid,256,0,s>>>(scores,work,pos,offset,stride,shift);
  NP_NEXT(detail,sel_thresh);
  decode_threshold<<<rows,256,0,s>>>(work,shift);
 }
 NP_GPU(detail,int(s==prof::pools[1].stream),s,sel_compact);
 decode_compact<false><<<grid,256,0,s>>>(scores,work,pos,offset,stride);
 decode_offsets<<<rows,256,0,s>>>(work);
 decode_compact<true><<<grid,256,0,s>>>(scores,work,pos,offset,stride);
 NP_NEXT(detail,sel_sort);
 decode_sort<<<rows,256,0,s>>>(scores,work,ranks,stride);
}
} // namespace nano::wave4::ref
