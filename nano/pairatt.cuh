// Two query heads share each key and value load. Both reductions preserve
// the order used by the single-head path.
__global__ void pair_attention(KV kv,F q,F out,int* pos,int *ids){
 int h=blockIdx.x*2,t=blockIdx.y,i=threadIdx.x;
 int n=min(*pos+t+1,2048);
 if(ids)ids+=t*2048;
 q+=(16*t+h)*256;
 __shared__ float sc[2][2048],query[2][256];
 query[0][i]=q[i];query[1][i]=q[256+i];__syncthreads();
 float mx=-CUDART_INF_F,my=-CUDART_INF_F;
 for(int j=i/32;j<n;j+=8){
  auto *key=kv.k+256*(ids?ids[j]:j);float a=0,b=0;
  #pragma unroll
  for(int l=0;l<8;l++){
   int r=l*32+i%32;float z=__half2float(key[r]);a+=z*query[0][r];b+=z*query[1][r];
  }
  a=ws(a)*0.0625f;b=ws(b)*0.0625f;mx=fmaxf(mx,a);my=fmaxf(my,b);
  if(i%32==0){sc[0][j]=a;sc[1][j]=b;}
 }
 mx=reduce(mx,true);my=reduce(my,true);
 float sa=0,sb=0;
 for(int j=i;j<n;j+=256){
  float a=__expf(sc[0][j]-mx),b=__expf(sc[1][j]-my);
  sc[0][j]=a;sc[1][j]=b;sa+=a;sb+=b;
 }
 sa=reduce(sa);sb=reduce(sb);
 float x=0,y=0;
 #pragma unroll 8
 for(int j=0;j<n;j++){
  float z=__half2float(kv.v[256*(ids?ids[j]:j)+i]);x+=sc[0][j]*z;y+=sc[1][j]*z;
 }
 out[(16*t+h)*256+i]=x/sa;out[(16*t+h+1)*256+i]=y/sb;
}
__global__ void scales_pre(F alpha,F beta,F A,F dt,float4 *out){
 int t=blockIdx.x,h=threadIdx.x;
 float a=alpha[t*H+h]+dt[h];float f=__expf(A[h]*(a>20?a:log1pf(__expf(a))));
 out[t*H+h]=make_float4(f,sigmoid(beta[t*72+h]),sigmoid(beta[t*72+24+h]),sigmoid(beta[t*72+48+h]));
}
__global__ void delta_pre(F x,float4 *factors,F st,F out,int n){
 int lane=threadIdx.x,h=blockIdx.x,col=blockIdx.y*4+threadIdx.y;
 int base=(h*64+col)*128+lane;
 float s[4];
 for(int r=0;r<4;r++)s[r]=st[base+32*r];
 #pragma unroll 2
 for(int t=0;t<n;t++,x+=R){
  float4 f=factors[t*H+h];
  for(int r=0;r<4;r++)s[r]*=f.x;
  #pragma unroll
  for(int b=0;b<3;b++){
   float dot=0,key[4];
   for(int r=0;r<4;r++){key[r]=x[D+(b*H+h)*128+lane+32*r];dot+=s[r]*key[r];}
   float step=(x[12288+(b*H+h)*64+col]-ws(dot))*(b==0?f.y:b==1?f.z:f.w);
   for(int r=0;r<4;r++)s[r]+=key[r]*step;
  }
  float u=0;
  for(int r=0;r<4;r++)u+=s[r]*x[h*128+lane+32*r];
  u=ws(u);if(!lane)out[t*1536+h*64+col]=u*0.08838834765f;
 }
 for(int r=0;r<4;r++)st[base+32*r]=s[r];
}

// Eight independent softmax partitions per row and head. Keep the channel
// pairs aligned even though the two scalar statistics follow the vector.
constexpr int DECODE_SPLITS=8;
struct alignas(8) DecodePart {
 float acc[256];
 float mx,sum;
};
static_assert(sizeof(DecodePart)==258*sizeof(float));

__global__ void splitk_decode_part(KV kv,const float *q,DecodePart *parts,
                                   const int *pos,const int *ids,int t0,int offset){
 int h=blockIdx.x*4,split=blockIdx.y,row=blockIdx.z,t=t0+row;
 int i=threadIdx.x,warp=i/32,lane=i%32;
 int len=min(*pos+offset+t+1,2048);
 int lo=len*split/DECODE_SPLITS,hi=len*(split+1)/DECODE_SPLITS;
 if(ids)ids+=row*2048;
 parts+=(row*16+h)*DECODE_SPLITS+split;
 __shared__ float2 query[4][128];
 __shared__ float sc[4][256];
 q+=(16*t+h)*256;
 #pragma unroll
 for(int a=0;a<4;a+=2)
  query[a+i/128][i%128]=reinterpret_cast<const float2*>(q+a*256)[i];
 __syncthreads();

 for(int j=lo+warp;j<hi;j+=8){
  int key=ids?ids[j]:j;
  auto k=reinterpret_cast<const half2*>(kv.k+key*256);
  float dot[4]={};
  #pragma unroll
  for(int l=lane;l<128;l+=32){
   float2 z=__half22float2(k[l]);
   #pragma unroll
   for(int a=0;a<4;a++){
    float2 x=query[a][l];
    dot[a]+=z.x*x.x;
    dot[a]+=z.y*x.y;
   }
  }
  #pragma unroll
  for(int a=0;a<4;a++){
   float score=ws(dot[a])*0.0625f;
   if(!lane)sc[a][j-lo]=score;
  }
 }
 __syncthreads();
 // One warp owns each softmax. Empty partitions retain (-inf, 0).
 if(warp<4){
  float mx=-CUDART_INF_F,sum=0;
  for(int j=lane;j<hi-lo;j+=32)mx=fmaxf(mx,sc[warp][j]);
  mx=wm(mx);
  for(int j=lane;j<hi-lo;j+=32){
   float v=__expf(sc[warp][j]-mx);
   sc[warp][j]=v;sum+=v;
  }
  sum=ws(sum);
  if(!lane){
   auto &part=parts[warp*DECODE_SPLITS];
   part.mx=mx;part.sum=sum;
  }
 }
 __syncthreads();
 // Each half-block owns 128 channel pairs on alternating keys. Reuse
 // the dead query tile to join the two lanes of accumulation per pair.
 int pair=i%128;
 float2 acc[4]={};
 #pragma unroll 8
 for(int j=lo+i/128;j<hi;j+=2){
  int key=ids?ids[j]:j;
  float2 z=__half22float2(reinterpret_cast<const half2*>(kv.v+key*256)[pair]);
  #pragma unroll
  for(int a=0;a<4;a++){
   float w=sc[a][j-lo];
   acc[a].x+=w*z.x;acc[a].y+=w*z.y;
  }
 }
 if(i>=128){
  #pragma unroll
  for(int a=0;a<4;a++)query[a][pair]=acc[a];
 }
 __syncthreads();
 if(i<128){
  #pragma unroll
  for(int a=0;a<4;a++){
   float2 b=query[a][pair];
   auto dst=reinterpret_cast<float2*>(parts[a*DECODE_SPLITS].acc);
   dst[pair]=make_float2(acc[a].x+b.x,acc[a].y+b.y);
  }
 }
}

__global__ void splitk_decode_merge(const DecodePart *parts,F out,int t0){
 int head=blockIdx.y*16+blockIdx.x,i=threadIdx.x;
 parts+=head*DECODE_SPLITS;
 float mx=-CUDART_INF_F;
 #pragma unroll
 for(int j=0;j<DECODE_SPLITS;j++)mx=fmaxf(mx,parts[j].mx);
 float sum=0,acc=0;
 #pragma unroll
 for(int j=0;j<DECODE_SPLITS;j++){
  float w=parts[j].sum>0?__expf(parts[j].mx-mx):0;
  sum+=w*parts[j].sum;
  acc+=w*parts[j].acc[i];
 }
 out[(t0*16+head)*256+i]=sum>0?acc/sum:0.f;
}
