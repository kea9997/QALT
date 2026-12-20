// Share key/value loads across four heads in causal and indexed prefill. Cache
// selected offsets once per block. Keep the FP32 reduction and accumulation order.
template<int N,int U,bool Dense=false> __global__ void grouped_attention(KV kv,const float* __restrict__ q,
                                                        float* out,const int* __restrict__ ids,const int* pos=nullptr){
 int h=blockIdx.x*N,t=blockIdx.y,i=threadIdx.x;
 int size=Dense?min(*pos+t+1,2048):2048;
 if constexpr(!Dense)ids+=t*2048;
 q+=(16*t+h)*256;
 __shared__ float sc[N][2048];
 __shared__ int ip[2048];
 if constexpr(!Dense)for(int j=i;j<size;j+=256)ip[j]=256*ids[j];
 __syncthreads();
 float v[N][8],mx[N],sum[N]={},result[N]={};
 #pragma unroll
 for(int a=0;a<N;a++){
  mx[a]=-CUDART_INF_F;
  #pragma unroll
  for(int k=0;k<8;k++)v[a][k]=q[256*a+k*32+i%32];
 }
 #pragma unroll 2
 for(int j=i/32;j<size;j+=8){
  const half *key=kv.k+(Dense?256*j:ip[j]);float acc[N]={};
  #pragma unroll
  for(int k=0;k<8;k++){
   float z=__half2float(key[k*32+i%32]);
   #pragma unroll
   for(int a=0;a<N;a++)acc[a]+=z*v[a][k];
  }
  #pragma unroll
  for(int a=0;a<N;a++){
   float z=ws(acc[a])*0.0625f;
   mx[a]=fmaxf(mx[a],z);
   if(i%32==0)sc[a][j]=z;
  }
 }
 #pragma unroll
 for(int a=0;a<N;a++)mx[a]=reduce(mx[a],true);
 #pragma unroll
 for(int j=i;j<size;j+=256){
  #pragma unroll
  for(int a=0;a<N;a++){
   float z=__expf(sc[a][j]-mx[a]);
   sc[a][j]=z;sum[a]+=z;
  }
 }
 #pragma unroll
 for(int a=0;a<N;a++)sum[a]=reduce(sum[a]);
 #pragma unroll U
 for(int j=0;j<size;j++){
  float z=__half2float(kv.v[(Dense?256*j:ip[j])+i]);
  #pragma unroll
  for(int a=0;a<N;a++)result[a]+=sc[a][j]*z;
 }
 #pragma unroll
 for(int a=0;a<N;a++)out[(16*t+h+a)*256+i]=result[a]/sum[a];
}
