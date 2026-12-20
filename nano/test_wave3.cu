// Standalone two-device verification. Exercise the same dispatch as libnano.
#include "nano.cu"
#include <cstdio>
#include <numeric>
#include <random>

namespace nano::wave3 {
mt19937 rng(0x30903);

template<class T> struct Buffer {
 T *p;
 explicit Buffer(size_t n):p(mem<T>(n)){}
 Buffer(const Buffer&)=delete;
 ~Buffer(){cudaFree(p);}
};
template<class T> void upload(T *p,const vector<T>& data){
 CK(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));
 CK(cudaStreamSynchronize(nullptr)); // production streams are nonblocking
}
template<class T> vector<T> readback(const T *p,size_t n){
 vector<T> v(n);
 CK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
 return v;
}
template<class T> void randomize(T *p,size_t n){
 uniform_real_distribution<float> dist(-1.f,1.f);
 vector<T> v(n);
 for(auto &x:v)x=T(dist(rng));
 upload(p,v);
}
void sync(Card &c){CK(cudaGetLastError());CK(cudaStreamSynchronize(c.s));}
float compare(string name,F ref,F got,int n,float limit){
 auto a=readback(ref,n),b=readback(got,n);
 float worst=0;
 for(int i=0;i<n;i++){
  float d=fabsf(a[i]-b[i]);
  if(!(d<limit)){
   fprintf(stderr,"%s at %d: reference=%g actual=%g error=%g\n",name.c_str(),i,a[i],b[i],d);
   throw runtime_error("numeric mismatch");
  }
  worst=max(worst,d);
 }
 return worst;
}

void attention_cases(Card &c){
 constexpr int width=16*256,cap=4096;
 Buffer<half> k(cap*256),v(cap*256);
 Buffer<float> ref(2*width);
 Buffer<int> ids(2*2048);
 KV kv{k.p,v.p,nullptr};
 randomize(k.p,cap*256);randomize(v.p,cap*256);randomize(c.p(3),2*width);
 vector<int> order(cap);
 iota(order.begin(),order.end(),0);
 shuffle(order.begin(),order.end(),rng);
 upload(ids.p,order);
 float worst=0;
 int cases=0,captures=0;
 auto check=[&](int start,int rows,int offset,int *indices,int t0,int key){
  c.n=rows+t0;c.start=start;
  CK(cudaMemcpyAsync(c.pos,&start,sizeof(start),cudaMemcpyHostToDevice,c.s));
  CK(cudaMemsetAsync(c.p(8),0xff,2*width*sizeof(float),c.s));
  attention<<<dim3(16,rows),256,0,c.s>>>(kv,c.p(3),ref.p,c.pos,indices,t0,offset);
  auto parts=reinterpret_cast<DecodePart*>(c.p(12));
  CK(cudaMemsetAsync(parts,0xff,sizeof(DecodePart),c.s));
  auto launch=[&](){++captures;c.decode_attention(kv,rows,indices,t0,offset);};
  if(!key){
   // Exercise empty partitions explicitly, below the dispatch threshold.
   splitk_decode_part<<<dim3(4,DECODE_SPLITS,rows),256,0,c.s>>>(
       kv,c.p(3),parts,c.pos,indices,t0,offset);
   splitk_decode_merge<<<dim3(16,rows),256,0,c.s>>>(parts,c.p(8),t0);
  }else if(key>=500){
   // Replay the exact pair for every shape, including artificial indexed
   // short contexts and two queries with a nonzero MTP offset.
   c.run(key,launch);
  }else{
   // Model head() narrowing to the last row inside the captured body.
   c.n+=offset;
   c.run_context(key,[&](){c.n-=offset;launch();c.n+=offset;},offset!=0);
  }
  sync(c);
  string desc="attention pos="+to_string(start)+" rows="+to_string(rows)+
    " offset="+to_string(offset)+" indexed="+to_string(indices!=nullptr)+" t0="+to_string(t0);
  if(key){
   bool split=readback(&parts->sum,1)[0]>0;
   if(split!=(c.fast_decode&&start+rows+t0+offset>=256))
    throw runtime_error(desc+" incorrect graph dispatch");
  }
  worst=max(worst,compare(desc,ref.p+t0*width,c.p(8)+t0*width,rows*width,1.e-5f));
  ++cases;
 };
 for(int rows:{1,2})for(int offset:{0,1})for(bool indexed:{false,true}){
  int key=110+rows*4+offset*2+int(indexed);
  int *idx=indexed?ids.p:nullptr;
  for(int len:{1,3,7})check(len-1,rows,offset,idx,0,0);
  int before=captures;
  for(int len:{256,257,512,1023,1024,2047,2048,256})
   check(len-1-offset,rows,offset,idx,0,500+key);
  if(captures!=before+1)throw runtime_error("expected one capture per split-K shape");
  // Exercise production graph admission across the 256 and 2048 boundaries.
  for(int end:{64,255,256,257,2048,64})
   check(end-rows-offset,rows,offset,idx,0,key);
  if(indexed)for(int end:{3072,4096,4097,8192,16384,32768,65536,C-1,C})
   check(end-rows-offset,rows,offset,idx,0,key);
 }
 // A two-token decode that straddles 2048 uses the second query row
 // with ranks starting at local row zero.
 check(2047,1,0,ids.p,1,130);
 for(int len:{256,2048,4096,C}){
  c.fast_decode=false;
  check(len-1,1,0,len>2048?ids.p:nullptr,0,131);
  c.fast_decode=true;
  check(len-1,1,0,len>2048?ids.p:nullptr,0,131);
 }
 if(c.graphs.empty())throw runtime_error("attention graphs not captured");
 printf("split-K: %d cases, %zu graphs, max_abs_err=%g\n",cases,c.graphs.size(),worst);
 for(auto &entry:c.graphs)CK(cudaGraphExecDestroy(entry.second));
 c.graphs.clear();
}
void fused_mix(Card &c){
 Buffer<half> m(9);
 Buffer<float> w(3),ref(6*D);
 for(int n:{1,2}){
  randomize(c.streams,3*n*D);randomize(c.p(10),n*D);randomize(c.p(12),n*D);
  randomize(w.p,3);randomize(m.p,9);
  size_t bytes=3*n*D*sizeof(float);
  CK(cudaMemcpyAsync(ref.p,c.streams,bytes,cudaMemcpyDeviceToDevice,c.s));
  combine<<<12*n,256,0,c.s>>>(c.p(10),c.p(12),c.p(2),n*D);
  mix<<<12*n,256,0,c.s>>>(ref.p,c.p(2),m.p,w.p);
  combine_mix<<<12*n,256,0,c.s>>>(c.streams,c.p(10),c.p(12),m.p,w.p);
  sync(c);
  auto want=readback(ref.p,3*n*D),got=readback(c.streams,3*n*D);
  if(memcmp(want.data(),got.data(),bytes))throw runtime_error("combine_mix bit mismatch");
 }
 puts("combine_mix: memcmp passed for 1 and 2 rows");
}

void dense(Card &c){
 int cases=0;float worst=0;
 c.plan=927|Card::LargeTile;
 for(int k:{768,3072,4096}){
  int pitch=k/256*272;
  Buffer<float> x(512*k);
  randomize(x.p,512*k);
  for(int m:{72,128,160,256,736,768,1536,2048,3072,4096,9216}){
   Buffer<float> y(512*m),ref(512*m);
   Buffer<B> w(m*pitch);
   vector<B> raw(m*pitch);
   for(auto &b:raw)b=B(rng());
   for(size_t j=0;j<raw.size();j+=272)for(int a=0;a<8;a++){
    half scale=__float2half_rn((1.f+(rng()%1024)/1024.f)*4.e-5f);
    memcpy(raw.data()+j+256+2*a,&scale,2);
   }
   upload(w.p,raw);
   for(int n:{16,48,64,80,128,192,256,512})for(bool relu:{false,true}){
    c.n=n;
    CK(cudaMemsetAsync(y.p,0xff,n*m*sizeof(float),c.s));
    c.mm({w.p,8,k,m,1},x.p,y.p,relu);
    // Untiled reference uses the same half operands and independent conversion.
    act16<<<n*k/2048,256,0,c.s>>>(x.p,c.halfx);
    dense8<1,8><<<dim3(m/8,n/16),dim3(32,8),0,c.s>>>(w.p,c.halfx,ref.p,k,m,relu);
    sync(c);
    string desc="dense n="+to_string(n)+" m="+to_string(m)+" k="+to_string(k)+" relu="+to_string(relu);
    worst=max(worst,compare(desc,ref.p,y.p,n*m,1.e-4f));++cases;
   }
  }
 }
 c.plan=0;
 printf("dense8: %d cases, max_abs_err=%g\n",cases,worst);
}

void dual(Engine &e){
 // One packed Q8 block per token suffices to test all 262144 rows. Each
 // marked token responds to a distinct input channel, including both seams.
 constexpr int k=256,pitch=272;
 const int tokens[]={17,65535,65536,131071,131072,V-1};
 vector<B> weights(size_t(V)*pitch);
 for(int j=0;j<6;j++){
  B *p=weights.data()+tokens[j]*pitch;
  p[j]=4;
  half scale=__float2half_rn(0.5f);
  memcpy(p+256,&scale,2);
 }
 auto &c=e.dev[1];
 for(int g=0;g<2;g++){
  CK(cudaSetDevice(g));
  B *half_w=mem<B>(weights.size()/2);
  CK(cudaMemcpy(half_w,weights.data()+(1-g)*weights.size()/2,weights.size()/2,cudaMemcpyHostToDevice));
  CK(cudaStreamSynchronize(nullptr));
  e.root[g].w["output.weight"]={half_w,8,k,V/2,1};
 }
 Buffer<B> full(weights.size());
 upload(full.p,weights);
 CK(cudaHostAlloc(&e.host,D*sizeof(float),cudaHostAllocPortable));
 CK(cudaHostAlloc(&e.staging,2*sizeof(Engine::Predictions),cudaHostAllocPortable));
 CK(cudaEventCreateWithFlags(&e.hid_ready,cudaEventDisableTiming));
 Buffer<float> seq(8*D);
 e.seq=seq.p;
 CK(cudaMemsetAsync(c.hid,0,8*D*sizeof(float),c.s));
 for(int j=0;j<7;j++){
  int n=1<<(j%4);
  vector<float> x(D,0.f);
  if(j==6)x[2]=x[5]=1.f; // equal cross-device maxima: lower token must win
  else x[j]=1.f;
  F hidden=e.seq+(n-1)*D;
  CK(cudaMemsetAsync(e.seq,0,8*D*sizeof(float),c.s));
  CK(cudaMemcpyAsync(hidden,x.data(),D*sizeof(float),cudaMemcpyHostToDevice,c.s));
  c.predict({full.p,8,k,V,1},hidden,1);
  sync(c);
  int ref=readback(c.chosen,1)[0];
  float ref_score=readback(c.vals,1)[0];
  int got;float score;
  e.dual_output(hidden,1,&got,&score);
  if(ref!=tokens[j==6?2:j]||ref_score!=2.f||got!=ref||score!=ref_score)
   throw runtime_error("dual_output mismatch in case "+to_string(j));
 }
 CK(cudaEventDestroy(e.hid_ready));
 CK(cudaFreeHost(e.host));CK(cudaFreeHost(e.staging));
 for(int g=0;g<2;g++){
  CK(cudaSetDevice(g));CK(cudaFree(e.root[g]("output").p));
 }
 puts("dual_output: 262144-token argmax and scores exact in all 7 cases");
}
} // namespace nano::wave3

int main(){
 using namespace nano;
 try{
  // Always test graph replay and split-K even in a shell set up for A/B runs.
  unsetenv("QALT_NO_GRAPH");unsetenv("QALT_NO_SPLITK_ATT");unsetenv("QALT_SERIAL_INDEX");
  Engine e{};
  e.dev[0].init(0);
  wave3::attention_cases(e.dev[0]);
  wave3::fused_mix(e.dev[0]);
  wave3::dense(e.dev[0]);
  e.dev[1].init(1);
  wave3::dual(e);
  puts("Wave 3 passed");
  return 0;
 }catch(const std::exception &ex){
  fprintf(stderr,"Wave 3 failed: %s\n",ex.what());return 1;
 }
}
