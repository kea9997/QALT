// Standalone tests. Compile this translation unit alone so the production
// kernels and their reference implementations use identical nvcc flags.
#include "nano.cu"
#include <cstdio>
#include <numeric>
#include <random>

namespace nano {
namespace test {
std::mt19937 rng(0x3090);
float sample(){return std::uniform_real_distribution<float>(-1.f,1.f)(rng);}
template<class T> struct Buffer {
 T *p;
 size_t size;
 explicit Buffer(size_t n):p(mem<T>(n)),size(n){}
 Buffer(const Buffer&)=delete;
 ~Buffer(){cudaFree(p);}
 void put(const vector<T>& v){
  if(v.size()>size)throw runtime_error("test buffer overflow");
  CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
 }
 vector<T> get(size_t count,size_t at=0)const{
  if(at+count>size)throw runtime_error("test read overflow");
  vector<T> v(count);
  CK(cudaMemcpy(v.data(),p+at,count*sizeof(T),cudaMemcpyDeviceToHost));
  return v;
 }
};
void randomize(Buffer<float>& b){
 vector<float> v(b.size);generate(v.begin(),v.end(),sample);b.put(v);
}
template<class T>void exact(string test,const vector<T>& expected,const vector<T>& actual){
 if(expected.size()!=actual.size())throw runtime_error(test+" size mismatch");
 for(size_t i=0;i<expected.size();i++)if(memcmp(&expected[i],&actual[i],sizeof(T))){
  fprintf(stderr,"%s at %zu expected %.12g got %.12g\n",test.c_str(),i,double(expected[i]),double(actual[i]));
  throw runtime_error("bitwise mismatch");
 }
}
void sync(){CK(cudaGetLastError());CK(cudaDeviceSynchronize());}

// Frozen pre-Wave-1 kernels.
template<int T> __global__ void reference_together(const B* __restrict__ w,const float* __restrict__ x,F y,int k,int m,int pitch,int* ids,int cols,bool relu){
 int row=blockIdx.x*4+threadIdx.y,lane=threadIdx.x,g=blockIdx.y;
 int z=g,expert=ids[z];
 int other=(g<10?10:0)+lane;
 unsigned mask=__ballot_sync(~0,lane<10&&ids[other]==expert);
 bool both=mask!=0;
 if(both&&g>=10)return;
 int next=both?__ffs(mask)+9:g;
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
__global__ void reference_route(F z,F bias,int *ids,F scales){
 int i=threadIdx.x,t=blockIdx.x;
 float prob=sigmoid(z[t*512+i]);float score=prob+bias[i];
 __shared__ float tmp[10];
 for(int a=0;a<10;a++){
  float best=reduce(score,true);
  int idx=int(-reduce(score==best?-float(i):-1000.f,true));
  if(i==idx){tmp[a]=prob;ids[t*10+a]=i;score=-CUDART_INF_F;}
 }
 __syncthreads();if(i<10){float sum=0;for(int j=0;j<10;j++)sum+=tmp[j];scales[t*10+i]=3.16f*tmp[i]/fmaxf(sum,1.e-6f);}
}

__global__ void reference_attention(half* kv,F q,F out,int* pos,int *ids,int t0){
 if(ids)ids+=blockIdx.y*2048;
 int head=blockIdx.x,t=t0+blockIdx.y,i=threadIdx.x;
 int n=min(*pos+t+1,2048);q+=(16*t+head)*256;
 __shared__ float sc[2048],query[256];
 query[i]=q[i];__syncthreads();
 float mx=-CUDART_INF_F;
 for(int j=i/32;j<n;j+=8){
  auto *key=kv+640*(ids?ids[j]:j);float s=0;
  for(int l=i%32;l<256;l+=32)s+=__half2float(key[l])*query[l];
  float a=ws(s)*0.0625f;mx=fmaxf(mx,a);if(i%32==0)sc[j]=a;
 }
 mx=reduce(mx,true);
 float sum=0;
 for(int j=i;j<n;j+=256){float v=__expf(sc[j]-mx);sc[j]=v;sum+=v;}
 sum=reduce(sum);
 float z=0;
 for(int j=0;j<n;j++)z+=sc[j]*__half2float(kv[640*(ids?ids[j]:j)+256+i]);
 out[(16*t+head)*256+i]=z/sum;
}

void test_attention(){
 constexpr int cap=4096,width=16*256;
 Buffer<half> old(cap*640);
 Buffer<float> k(cap*256),v(cap*256),ik(cap*128),q(2*width),ref(2*width),out(2*width);
 Buffer<int> pos(1),ids(4096);
 Layer l;l.allocate_kv(cap);KV kv=l.planes();
 randomize(k);randomize(v);randomize(ik);randomize(q);
 vector<half> interleaved(old.size);
 auto keys=k.get(k.size),values=v.get(v.size);
 for(int j=0;j<cap*256;j++){
  interleaved[j/256*640+j%256]=__float2half_rn(keys[j]);
  interleaved[j/256*640+256+j%256]=__float2half_rn(values[j]);
 }
 old.put(interleaved);
 pos.put({0});kvstore<<<cap,256>>>(kv,k.p,v.p,ik.p,pos.p);
 for(int start:{0,46,254,255,256,2046,2047,2048,4094}){
  pos.put({start});
  vector<int> indices(4096);
  for(int t=0;t<2;t++){
   vector<int> order(start+t+1);iota(order.begin(),order.end(),0);
   shuffle(order.begin(),order.end(),rng);
   if(order.size()>2048)copy_n(order.begin(),2048,indices.begin()+2048*t);
  }
  ids.put(indices);
  for(int t=0;t<2;t++){
   auto ranks=start+t+1>2048?ids.p+2048*t:nullptr;
   reference_attention<<<16,256>>>(old.p,q.p,ref.p,pos.p,ranks,t);
  }
  if(start==2047){
   attention<<<16,256>>>(kv,q.p,out.p,pos.p,nullptr,0);
   attention<<<16,256>>>(kv,q.p,out.p,pos.p,ids.p+2048,1);
  }else attention<<<dim3(16,2),256>>>(kv,q.p,out.p,pos.p,start>=2048?ids.p:nullptr,0);
  sync();
  auto want=ref.get(ref.size);
  exact("attention",want,out.get(out.size));
  attention<<<16,256>>>(kv,q.p+width,out.p,pos.p,start>=2047?ids.p+2048:nullptr,0,1);
  sync();
  exact("last row",ref.get(width,width),out.get(width));
  if(start!=2047){
   pair_attention<<<dim3(8,2),256>>>(kv,q.p,out.p,pos.p,start>=2048?ids.p:nullptr);
   sync();exact("paired attention",want,out.get(out.size));
  }
  if(start>=2048){
   grouped_attention<4,16><<<dim3(4,2),256>>>(kv,q.p,out.p,ids.p);
   sync();exact("grouped attention",want,out.get(out.size));
  }else if(start<=2046){
   grouped_attention<4,16,true><<<dim3(4,2),256>>>(kv,q.p,out.p,nullptr,pos.p);
   sync();exact("causal grouped attention",want,out.get(out.size));
  }
 }
 CK(cudaFree(l.kv));
 puts("split KV attention passed");
}

void test_index(){
 Buffer<uint2> keys(size_t(C)*32);
 Buffer<float> q(1024),w(8),sc(2*C),ref(C),input(256),ik(128);
 Buffer<int> pos(1),order(C),ranks(4096),expected(C);
 Buffer<float> sorted(C);
 Buffer<DecodeSelection> work(2);
 vector<int> sequence(C);
 iota(sequence.begin(),sequence.end(),0);order.put(sequence);
 size_t bytes=0;
 CK(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,ref.p,sorted.p,order.p,expected.p,C));
 Buffer<B> aux(bytes);
 randomize(q);randomize(w);
 // Exercise kvstore at a nonzero row with two different physical capacities.
 for(int cap:{16384,C}){
  Layer l;l.allocate_kv(cap);KV kv=l.planes();
  randomize(input);randomize(ik);pos.put({cap-1});
  kvstore<<<1,256>>>(kv,input.p,input.p,ik.p,pos.p);
  sync();
  auto v=ik.get(128);
  vector<unsigned short> packed(128),want(128);
  CK(cudaMemcpy(packed.data(),kv.ik+(cap-1)*32,256,cudaMemcpyDeviceToHost));
  for(int j=0;j<128;j++)want[4*(j%32)+j/32]=__half_as_ushort(__float2half_rn(v[j]));
  exact("kvstore index plane",want,packed);
  CK(cudaFree(l.kv));
 }
 vector<uint2> packed(keys.size);
 for(auto &x:packed){
  auto halves=[](){
   half2 a=__floats2half2_rn(sample(),sample());
   unsigned bits;memcpy(&bits,&a,4);return bits;
  };
  x=make_uint2(halves(),halves());
 }
 keys.put(packed);
 Card graph;
 CK(cudaStreamCreateWithFlags(&graph.s,cudaStreamNonBlocking));
 // End lengths just below bucket boundaries exercise graph replay and
 // stale score tails. N=2 at 2049 includes the 2048-key first row.
 for(int len:{2049,2050,4095,4096,4097,8192,8193,16384,16385,32768,32769,65536,65537,131072,131073,196608,262143,262144}){
  if(len>C)continue;
  int stride=4096<<bucket_id(len);
  for(int n:{1,2}){
   pos.put({len-n});sync();
   graph.start=len-n;graph.n=n;
   graph.run_context(500+n,[&](){
    if(n==1)index_decode<1><<<stride/4,dim3(32,4),0,graph.s>>>(keys.p,q.p,w.p,sc.p,pos.p,0,stride);
    else index_decode<2><<<stride/4,dim3(32,4),0,graph.s>>>(keys.p,q.p,w.p,sc.p,pos.p,0,stride);
   });
   sync();
   for(int t=0;t<n;t++){
    int count=len-n+t+1;
    index_q<<<(count+3)/4,dim3(32,4)>>>(keys.p,q.p+t*512,w.p+t*4,ref.p,nullptr,count);
    sync();
    exact("index_decode n="+to_string(n)+" t="+to_string(t)+" len="+to_string(len),
          ref.get(count),sc.get(count,t*stride));
   }
  }
  // Use the second query in isolation, as in last-row-only draft().
  pos.put({len-2});
  index_decode<1><<<stride/4,dim3(32,4)>>>(keys.p,q.p+512,w.p+4,sc.p,pos.p,1,stride);
  sync();exact("draft query offset",ref.get(len),sc.get(len));

  vector<float> data(2*stride);
  for(int pattern=0;pattern<5;pattern++){
   for(auto &x:data){
    if(pattern==0)x=sample();
    if(pattern==1)x=float(int(rng()%17)-8);
    if(pattern==2)x=rng()%2?-0.f:0.f;
    if(pattern==3)x=1.f;
    if(pattern==4)x=rng()%16?(rng()%2?-0.f:0.f):sample();
   }
   sc.put(data);
   for(int n:{1,2}){
    int offset=n==1?1:0;
    pos.put({len-n-offset});sync();
    graph.start=len-n-offset;graph.n=n+offset;
    graph.run_context(600+n,[&](){
     select_decode(sc.p,ranks.p,work.p,pos.p,offset,stride,n,graph.s);
    });
    sync();
    for(int t=0;t<n;t++){
     int count=len-n+t+1;
     size_t temp=bytes;
     CK(cub::DeviceRadixSort::SortPairsDescending(aux.p,temp,sc.p+t*stride,sorted.p,order.p,expected.p,count));
     sync();
     exact("select_decode len="+to_string(len)+" pattern="+to_string(pattern)+" row="+to_string(t),
           expected.get(2048),ranks.get(2048,t*2048));
    }
   }
  }
  printf("index and selection passed through %d\n",len);
 }
 for(auto &g:graph.graphs)CK(cudaGraphExecDestroy(g.second));
 CK(cudaStreamDestroy(graph.s));
}
void test_route(){
 constexpr int rows=32;
 Buffer<float> z(512*rows),bias(512),a(rows*10),b(rows*10);
 Buffer<int> i(rows*10),j(rows*10);
 for(int pattern=0;pattern<4;pattern++){
  vector<float> logits(z.size),offset(bias.size);
  for(auto &v:logits)v=pattern<2?sample():pattern==2?float(rng()%5):0.f;
  for(auto &v:offset)v=pattern==0?sample():0.f;
  z.put(logits);bias.put(offset);
  reference_route<<<rows,512>>>(z.p,bias.p,i.p,a.p);
  route<<<rows,512>>>(z.p,bias.p,j.p,b.p);
  sync();
  exact("route expert ids",i.get(i.size),j.get(j.size));
  exact("route scales",a.get(a.size),b.get(b.size));
 }
 puts("router passed");
}
template<int N,int M> void test_gemv(const int (&width)[M]){
 int rows=accumulate(width,width+M,0);
 constexpr int pitch=D/256*272;
 Buffer<B> weights(size_t(rows)*pitch);
 vector<B> bytes(weights.size);
 for(auto &x:bytes)x=B(rng());
 for(size_t i=0;i<bytes.size();i+=272)for(int j=0;j<8;j++){
  half scale=__float2half_rn(sample()/64.f);
  memcpy(bytes.data()+i+256+2*j,&scale,2);
 }
 weights.put(bytes);
 Buffer<float> x(N*D),y(N*rows),ref(N*rows);randomize(x);
 Projections<M> group;
 dim3 block(32,4);
 int off=0;
 for(int i=0;i<M;i++){
  W w{weights.p+size_t(off)*pitch,8,D,width[i],1};
  group.mat[i]={w,y.p+off*N};
  gemv<8,N><<<(w.m+3)/4,block>>>(w.p,x.p,ref.p+off*N,D,w.m,pitch,nullptr,0,false);
  off+=w.m;
 }
 gemv8_fused<N,M><<<(rows+3)/4,block>>>(group,x.p);
 sync();
 exact("gemv8_fused N="+to_string(N)+" M="+to_string(M),ref.get(ref.size),y.get(y.size));
 printf("fused Q8 N=%d M=%d passed\n",N,M);
}
template<int T> void test_pair(){
 constexpr int k=768,m=64,pitch=k/256*(T==18?98:110);
 Buffer<B> weights(20*m*pitch);
 vector<B> bytes(weights.size);
 for(auto &x:bytes)x=B(rng());
 for(size_t i=0;i<bytes.size();i+=pitch/(k/256)){
  half scale=__float2half_rn(sample()/1024.f);
  memcpy(bytes.data()+i,&scale,2);
 }
 weights.put(bytes);
 Buffer<int> ids(20);
 Buffer<PairList> desc(1);
 Buffer<float> x(20*k),ref(20*m),out(20*m);randomize(x);
 for(int overlap:{0,1,5,9,10}){
  vector<int> slots(20);
  iota(slots.begin(),slots.begin()+10,0);
  iota(slots.begin()+10,slots.end(),10-overlap);
  shuffle(slots.begin()+10,slots.end(),rng);ids.put(slots);
  pair_jobs<<<1,32>>>(ids.p,desc.p);
  sync();
  if(desc.get(1)[0].count!=20-overlap)throw runtime_error("pair_jobs count");
  for(int cols:{1,10}){
   dim3 grid(m/4,20),block(32,4);
   CK(cudaMemset(out.p,0xff,out.size*sizeof(float)));
   reference_together<T><<<grid,block>>>(weights.p,x.p,ref.p,k,m,pitch,ids.p,cols,cols==1);
   together<T><<<grid,block>>>(weights.p,x.p,out.p,k,m,pitch,desc.p,cols,cols==1);
   sync();
   exact("paired experts T="+to_string(T),ref.get(ref.size),out.get(out.size));
  }
 }
 printf("paired experts T=%d passed\n",T);
}
void test_graphs(){
 if(getenv("QALT_NO_GRAPH"))return;
 Card c;
 CK(cudaStreamCreateWithFlags(&c.s,cudaStreamNonBlocking));
 Buffer<int> scratch(1);
 int calls=0;
 auto op=[&](){++calls;CK(cudaMemsetAsync(scratch.p,0,sizeof(int),c.s));};
 for(int key=1000;key<1020;key++)c.run(key,op);
 for(int key=4000;key<4020;key++)c.run(key,op);
 c.run(4000,op);c.run(4019,op);
 if(c.graphs.size()!=38||calls!=41)throw runtime_error("graph admission");
 try{c.run(2000,[&](){op();throw logic_error("intentional capture failure");});}
 catch(const logic_error&){}
 cudaStreamCaptureStatus status;
 CK(cudaStreamIsCapturing(c.s,&status));
 if(status!=cudaStreamCaptureStatusNone||c.graphs.count(2000))throw runtime_error("capture cleanup");
 c.run(2000,op);sync();
 for(auto &g:c.graphs)CK(cudaGraphExecDestroy(g.second));
 CK(cudaStreamDestroy(c.s));
 puts("graph admission and cleanup passed");
}
void run(){
 test_graphs();test_attention();test_index();test_route();
 const int gdp[]={3072,9216,4608,24,72,1536},mqa[]={4096,256,256,128};
 test_gemv<1>(gdp);test_gemv<2>(gdp);test_gemv<1>(mqa);test_gemv<2>(mqa);
 test_pair<18>();test_pair<21>();
}
}
}
int main(){
 try{nano::test::run();puts("Wave 1 parity passed");return 0;}
 catch(const std::exception &e){fprintf(stderr,"Wave 1 failed: %s\n",e.what());return 1;}
}
