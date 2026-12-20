// Stable, causal selection. Match the ascending IEEE key transform used by
// DeviceRadixSort (including equal zeroes) before reversing the order.
__device__ __forceinline__ unsigned score_key(float x){
 unsigned u=__float_as_uint(x);
 if((u<<1)==0)u=0;
 return u ^ ((u>>31)?~0u:0x80000000u);
}
// One block per query. Only the 2048 winners enter the final full sort.
// Every warp owns a contiguous range, so equal scores keep the earlier key.
__global__ void select_long(const float* scores,int* ranks,int first,int stride,const int* pos=nullptr){
 constexpr int K=2048, W=8;
 using Sort=cub::BlockRadixSort<unsigned,256,8,int>;
 using Scan=cub::BlockScan<int,256>;
 __shared__ union Work {
  typename Sort::TempStorage sort;
  typename Scan::TempStorage scan;
 } work;
 __shared__ int bins[256],bucket,skip,winners[K];
 __shared__ int gt[W],eq[W];
 int t=threadIdx.x,warp=t/32,lane=t%32;
 int count=(pos?*pos:0)+first+blockIdx.x;
 scores+=size_t(blockIdx.x)*stride;
 ranks+=blockIdx.x*K;
 unsigned prefix=0,mask=0;
 int need=K;
 #pragma unroll 1
 for(int shift=24;shift>=0;shift-=8){
  bins[t]=0;
  __syncthreads();
  for(int j=t;j<count;j+=256){
   unsigned key=score_key(scores[j]);
   if((key&mask)==prefix){
    int digit=(key>>shift)&255;
    unsigned peers=__match_any_sync(__activemask(),digit);
    if(lane==__ffs(peers)-1)atomicAdd(&bins[digit],__popc(peers));
   }
  }
  __syncthreads();
  int size=bins[255-t],before;
  Scan(work.scan).ExclusiveSum(size,before);
  if(before<need&&before+size>=need){bucket=255-t;skip=before;}
  __syncthreads();
  prefix|=unsigned(bucket)<<shift;
  need-=skip;
  mask|=255u<<shift;
  __syncthreads();
 }
 const int span=((count+255)/256)*32;
 const int start=warp*span,end=min(start+span,count);
 int a=0,b=0;
 for(int j=start+lane;j<end;j+=32){
  unsigned key=score_key(scores[j]);
  a+=key>prefix;b+=key==prefix;
 }
 int greater=int(ws(float(a))),equal_count=int(ws(float(b)));
 if(!lane){gt[warp]=greater;eq[warp]=equal_count;}
 __syncthreads();
 a=0;b=0;
 for(int i=0;i<warp;i++){a+=gt[i];b+=eq[i];}
 unsigned lower=(1u<<lane)-1;
 for(int j=start;j<end;j+=32){
  bool valid=j+lane<end;
  unsigned key=valid?score_key(scores[j+lane]):0;
  unsigned above=__ballot_sync(~0u,valid&&key>prefix);
  unsigned equal=__ballot_sync(~0u,valid&&key==prefix);
  if(valid&&key>prefix)winners[a+__popc(above&lower)]=j+lane;
  if(valid&&key==prefix){
   int rank=b+__popc(equal&lower);
   if(rank<need)winners[K-need+rank]=j+lane;
  }
  a+=__popc(above);b+=__popc(equal);
 }
 __syncthreads();
 unsigned keys[8];int ids[8];
 #pragma unroll
 for(int j=0;j<8;j++){
  ids[j]=winners[t*8+j];keys[j]=score_key(scores[ids[j]]);
 }
 Sort(work.sort).SortDescendingBlockedToStriped(keys,ids);
 #pragma unroll
 for(int j=0;j<8;j++)ranks[j*256+t]=ids[j];
}
__global__ void pack_query(const float *x,float4 *y,int rows){
 int a=threadIdx.x, i=blockIdx.x*8+threadIdx.y;
 if(i<rows*4){x+=i*128+a;y[i*32+a]=make_float4(x[0],x[32],x[64],x[96]);}
}
__device__ __forceinline__ float4 widen_key(uint2 v){
 float2 a=__half22float2(*reinterpret_cast<half2*>(&v.x));
 float2 b=__half22float2(*reinterpret_cast<half2*>(&v.y));
 return make_float4(a.x,a.y,b.x,b.y);
}
__device__ __forceinline__ float dot4(float4 x,float4 y){
 float v=0;
 v+=x.x*y.x;v+=x.y*y.y;v+=x.z*y.z;v+=x.w*y.w;
 return v;
}
// Each logical lane owns up to four key positions. Summation of the
// original 32 lanes is split between registers and a sub-warp XOR tree.
template<int Lanes,int R,int X>
__global__ void tile_score(const uint2* __restrict__ keys,const float4* __restrict__ q,
                          const float* __restrict__ weights,float* scores,
                          int first,int stride,int rows){
 constexpr int N=32/Lanes;
 int lane=threadIdx.x%Lanes;
 int pos=(blockIdx.x*blockDim.y+threadIdx.y)*N*X+(threadIdx.x/Lanes);
 int base=blockIdx.y*R;
 if((pos/N)*N>=first+min(rows,base+R)-1)return;
 float out[X][R]={};
 #pragma unroll
 for(int h=0;h<4;h++){
  float d[X][R][N];
  #pragma unroll
  for(int a=0;a<N;a++){
   float4 k[X];
   #pragma unroll
   for(int x=0;x<X;x++){
    int i=min(pos+x*N,first+rows-2);
    k[x]=widen_key(keys[i*32+a*Lanes+lane]);
   }
   #pragma unroll
   for(int r=0;r<R;r++){
    float4 v=q[(min(base+r,rows-1)*4+h)*32+a*Lanes+lane];
    #pragma unroll
    for(int x=0;x<X;x++)d[x][r][a]=dot4(k[x],v);
   }
  }
  #pragma unroll
  for(int x=0;x<X;x++){
   #pragma unroll
   for(int r=0;r<R;r++){
    #pragma unroll
    for(int size=N/2;size;size/=2){
     #pragma unroll
     for(int i=0;i<size;i++)d[x][r][i]+=d[x][r][i+size];
    }
    float val=d[x][r][0];
    #pragma unroll
    for(int i=Lanes/2;i;i/=2)val+=__shfl_xor_sync(~0u,val,i);
    out[x][r]+=fmaxf(0.f,val)*weights[min(base+r,rows-1)*4+h];
   }
  }
 }
 if(!lane){
  #pragma unroll
  for(int r=0;r<R;r++)for(int x=0;x<X;x++){
   int j=pos+x*N;
   if(base+r<rows&&j<first+base+r)scores[(base+r)*stride+j]=out[x][r];
  }
 }
}

// A graph fixes the launch shape, never the causal length.
inline int bucket_id(int length){
 int b=0;while((4096<<b)<length)++b;
 return b;
}
constexpr int KeysPerWarp=8;
template<int N>
__global__ void index_decode(const uint2* __restrict__ keys,const float* __restrict__ q,
                             const float* __restrict__ w,F scores,const int* pos,int offset,int stride){
 int first=(blockIdx.x*4+threadIdx.y)*KeysPerWarp,a=threadIdx.x;
 int base=*pos+offset;
 if(first>=base+N)return;
 float4 query[N*4];float weight[N*4];
 #pragma unroll
 for(int j=0;j<N*4;j++){
  auto p=q+j*128+a;
  query[j]=make_float4(p[0],p[32],p[64],p[96]);
  weight[j]=w[j];
 }
 #pragma unroll 1
 for(int i=first;i<min(first+KeysPerWarp,base+N);i++){
  float4 k=widen_key(keys[i*32+a]);
  #pragma unroll
  for(int t=0;t<N;t++){
   float v=0;
   #pragma unroll
   for(int h=0;h<4;h++){
    float z=dot4(k,query[4*t+h]);
    v+=fmaxf(0.f,ws(z))*weight[4*t+h];
   }
   if(!a&&i<=base+t)scores[t*stride+i]=v;
  }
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
template<int Shift> __global__ void decode_histogram(const float* scores,DecodeSelection* work,
                                                     const int* pos,int offset,int stride){
 constexpr unsigned mask=~(0xffffffffu>>(24-Shift));
 int t=blockIdx.y,i=threadIdx.x,count=*pos+offset+t+1;
 auto &row=work[t];
 unsigned prefix=Shift==24?0:row.prefix;
 __shared__ int bins[256];
 bins[i]=0;
 __syncthreads();
 auto add_score=[&](float v){
  unsigned key=score_key(v);
  if((key&mask)==prefix){
   int digit=(key>>Shift)&255;
   unsigned peers=__match_any_sync(__activemask(),digit);
   if((i&31)==__ffs(peers)-1)atomicAdd(&bins[digit],__popc(peers));
  }
 };
 scores+=t*stride;
 // Production strides are power-of-two buckets. Never load a stale tail.
 for(int j=(blockIdx.x*256+i)*4;j<count;j+=1024*gridDim.x){
  if(j+3<count&&!(reinterpret_cast<uintptr_t>(scores)&15)){
   float4 v=*reinterpret_cast<const float4*>(scores+j);
   add_score(v.x);add_score(v.y);add_score(v.z);add_score(v.w);
  }else{
   for(int k=j;k<min(count,j+4);k++)add_score(scores[k]);
  }
 }
 __syncthreads();
 row.hist[blockIdx.x][i]=bins[i];
}
template<int Shift> __global__ void decode_threshold(DecodeSelection* work,int blocks){
 using Scan=cub::BlockScan<int,256>;
 __shared__ typename Scan::TempStorage tmp;
 auto &row=work[blockIdx.x];
 int digit=255-threadIdx.x,total=0,before;
 int need=Shift==24?2048:row.need;
 unsigned prefix=Shift==24?0:row.prefix;
 #pragma unroll 8
 for(int b=0;b<blocks;b++)total+=row.hist[b][digit];
 __syncthreads();
 Scan(tmp).ExclusiveSum(total,before);
 if(before<need&&before+total>=need){
  row.prefix=prefix|(unsigned(digit)<<Shift);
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
 // Limit the serial threshold CTA's reads for shorter buckets.
 int blocks=min(DecodeBlocks,stride/1024);
 auto pass=[&](auto shift){
  constexpr int bit=decltype(shift)::value;
  NP_GPU(detail,int(s==prof::pools[1].stream),s,sel_hist);
  decode_histogram<bit><<<dim3(blocks,rows),256,0,s>>>(scores,work,pos,offset,stride);
  NP_NEXT(detail,sel_thresh);
  decode_threshold<bit><<<rows,256,0,s>>>(work,blocks);
 };
 pass(integral_constant<int,24>{});
 pass(integral_constant<int,16>{});
 pass(integral_constant<int,8>{});
 pass(integral_constant<int,0>{});
 NP_GPU(detail,int(s==prof::pools[1].stream),s,sel_compact);
 decode_compact<false><<<grid,256,0,s>>>(scores,work,pos,offset,stride);
 decode_offsets<<<rows,256,0,s>>>(work);
 decode_compact<true><<<grid,256,0,s>>>(scores,work,pos,offset,stride);
 NP_NEXT(detail,sel_sort);
 decode_sort<<<rows,256,0,s>>>(scores,work,ranks,stride);
}
