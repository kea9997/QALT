// Compile as one translation unit to exercise production dispatch and kernels.
#include "nano.cu"
#include <cstdio>
#include <algorithm>
#include <numeric>
#include <random>

namespace nano::wave2 {
mt19937 rng(0x30902);
constexpr int fast_plan=927;

template<class T> vector<T> readback(const T* p,size_t n){
 vector<T> v(n);
 CK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));
 return v;
}
template<class T> struct Buffer{
 size_t n;
 T *p;
 explicit Buffer(size_t count):n(count),p(mem<T>(count)){}
 Buffer(const Buffer&)=delete;
 ~Buffer(){cudaFree(p);}
 void put(const vector<T>& v){
  if(v.size()>n)throw runtime_error("buffer overflow");
  CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
  CK(cudaStreamSynchronize(nullptr)); // Card uses a nonblocking stream
 }
 vector<T> get()const{return readback(p,n);}
};
void sync(Card& c){CK(cudaGetLastError());CK(cudaStreamSynchronize(c.s));}
template<class T>void randomize(Buffer<T>& b,float scale=1.f){
 uniform_real_distribution<float> dist(-scale,scale);
 vector<T> v(b.n);
 for(auto &x:v)x=T(dist(rng));
 b.put(v);
}
template<class T>void exact(string name,const vector<T>& a,const vector<T>& b){
 if(a.size()!=b.size()||memcmp(a.data(),b.data(),a.size()*sizeof(T)))
  throw runtime_error(name+" bit mismatch");
}
template<class T>float error(string name,const vector<T>& a,const vector<T>& b,float limit){
 if(a.size()!=b.size())throw runtime_error(name+" wrong size");
 float worst=0;size_t index=0;
 for(size_t i=0;i<a.size();i++){
  float diff=fabsf(float(a[i])-float(b[i]));
  if(!isfinite(diff))throw runtime_error(name+" non-finite result");
  if(diff>worst){worst=diff;index=i;}
 }
 if(worst>=limit){
  fprintf(stderr,"%s max_abs_err=%g at %zu, ref=%g got=%g (limit %g)\n",
          name.c_str(),worst,index,float(a[index]),float(b[index]),limit);
  throw runtime_error(name+" tolerance exceeded");
 }
 return worst;
}
// Repacked Q8 and raw IQ blocks. Keep scale fields finite and vary each group.
void quantize(Buffer<B>& b,int type){
 vector<B> v(b.n);
 for(auto &x:v)x=B(rng());
 int bytes=type==8?272:type==18?98:110;
 for(size_t j=0;j<v.size();j+=bytes){
  for(int g=0;g<(type==8?8:1);g++){
   half scale=__float2half_rn((1.f+(rng()%1024)/1024.f)*(type==8?4.e-5f:6.e-5f));
   memcpy(v.data()+j+(type==8?256+2*g:0),&scale,2);
  }
 }
 b.put(v);
}

void dense(Card& c){
 float worst_old=0,worst_fp32=0;int cases=0;
 for(int k:{768,3072,4096})for(int m:{128,256,768,3072,4096,9216,160,72,24}){
  int pitch=k/256*272;
  Buffer<B> w(m*pitch);quantize(w,8);
  Buffer<float> x(512*k),y(512*m),old(512*m),ref(512*m);randomize(x);
  for(int n:{16,48,64,256,512,80})for(bool relu:{false,true}){
   c.n=n;c.plan=fast_plan;
   c.mm({w.p,8,k,m,1},x.p,y.p,relu);
   // Reference and new paths convert independently.
   act16<<<n*k/2048,256,0,c.s>>>(x.p,c.halfx);
   int lead=n/64*64;
   if(lead)dense8<4,8><<<dim3(m/8,lead/64),dim3(32,8),0,c.s>>>(w.p,c.halfx,old.p,k,m,relu);
   if(lead<n)dense8<1,8><<<dim3(m/8,(n-lead)/16),dim3(32,8),0,c.s>>>(
       w.p,c.halfx+lead*k/8,old.p+lead*m,k,m,relu);
   gemv<8,8><<<dim3(m/4,n/8),dim3(32,4),0,c.s>>>(w.p,x.p,ref.p,k,m,pitch,nullptr,0,relu);
   sync(c);
   auto got=readback(y.p,n*m);
   string shape="n="+to_string(n)+" m="+to_string(m)+" k="+to_string(k)+" relu="+to_string(relu);
   worst_old=max(worst_old,error("dense8 "+shape,readback(old.p,n*m),got,1.e-4f));
   worst_fp32=max(worst_fp32,error("gemv8 "+shape,readback(ref.p,n*m),got,1.e-3f));
   ++cases;
  }
 }
 printf("Q8 %d cases max_abs_err vs dense8=%g vs FP32=%g\n",cases,worst_old,worst_fp32);
}

template<int T,bool Wide>void experts(Card& c){
 constexpr int n=16,k=768,m=4096,slots=n*10,pitch=k/256*(T==18?98:110);
 constexpr int down_pitch=m/256*(T==18?98:110);
 Buffer<B> up(2*m*pitch),down(2*k*down_pitch);quantize(up,T);quantize(down,T);
 Buffer<float> x(n*k),fp(slots*m),ref(slots*k),got(slots*k);randomize(x);
 Buffer<half> direct(slots*m),rounded(slots*m);
 vector<int> perm(slots);iota(perm.begin(),perm.end(),0);shuffle(perm.begin(),perm.end(),rng);
 vector<Jobs> jobs(1);
 for(int start=0;start<slots;){
  int len=min(slots-start,int(jobs.size()%3==1?(Wide?16:8):jobs.size()%3==2?(Wide?9:3):1));
  jobs.push_back({start,len,int(jobs.size()%2)});start+=len;
 }
 jobs[0].len=int(jobs.size())-1;
 CK(cudaMemcpy(c.perm,perm.data(),slots*sizeof(int),cudaMemcpyHostToDevice));
 CK(cudaMemcpy(c.jobs,jobs.data(),jobs.size()*sizeof(Jobs),cudaMemcpyHostToDevice));
 CK(cudaStreamSynchronize(nullptr));
 c.n=n;c.plan=Wide?fast_plan:fast_plan&~8;
 c.convert_act16(x.p,n,k);
 dim3 block(32,4);
 // Poison each destination differently so a missing write cannot silently pass.
 CK(cudaMemsetAsync(fp.p,0xff,fp.n*sizeof(float),c.s));
 CK(cudaMemsetAsync(direct.p,0,direct.n*sizeof(half),c.s));
 auto fp32=[&](B* weights,const uint4* input,F output,int in,int out,int stride,int cols){
  iqmma<T,Wide,false><<<dim3(out/64,jobs[0].len),block,0,c.s>>>(
      weights,input,output,in,out,stride,c.perm,c.jobs,cols,cols==1);
 };
 fp32(up.p,c.halfx,fp.p,k,m,pitch,1);
 act16<<<slots*m/2048,256,0,c.s>>>(fp.p,reinterpret_cast<uint4*>(rounded.p));
 c.expert_tc<true>({up.p,T,k,m,2},c.halfx,direct.p);
 fp32(down.p,reinterpret_cast<const uint4*>(rounded.p),ref.p,m,k,down_pitch,10);
 c.expert_tc<false>({down.p,T,m,k,2},reinterpret_cast<const uint4*>(direct.p),got.p);
 sync(c);
 exact("direct IQ intermediate",rounded.get(),direct.get());
 exact("IQ down",ref.get(),got.get());
 printf("IQ%d wide=%d direct half and down bit-exact\n",T,Wide);
}

void router(Card& c){
 constexpr int n=64,m=512;
 Buffer<float> w(m*D),x(n*D),y(n*m),ref(n*m),bias(m),scales(n*10);
 Buffer<int> ids(n*10),ids_ref(n*10);
 randomize(w,.015f);randomize(x);randomize(bias,.01f);
 c.n=n;c.plan=fast_plan;
 c.mm({reinterpret_cast<B*>(w.p),0,D,m,1},x.p,y.p);
 cublasMath_t mode;CK_BLAS(cublasGetMathMode(c.blas,&mode));
 if(mode!=CUBLAS_PEDANTIC_MATH)throw runtime_error("router math mode");
 gemv<0,8><<<dim3(m/4,n/8),dim3(32,4),0,c.s>>>(
     reinterpret_cast<B*>(w.p),x.p,ref.p,D,m,D*4,nullptr,0,false);
 route<<<n,512,0,c.s>>>(ref.p,bias.p,ids_ref.p,scales.p);
 route<<<n,512,0,c.s>>>(y.p,bias.p,ids.p,scales.p);
 sync(c);
 float worst=error("router",ref.get(),y.get(),1.e-5f);
 exact("router top 10",ids_ref.get(),ids.get());
 printf("router max_abs_err=%g, ordered top-10 match\n",worst);
}

void prime(Card& c){
 constexpr int n=48;
 c.n=n;
 Layer l;
 Buffer<bf> eh(2*D*D),wk(D*256),wv(D*256),wi(D*128);
 Buffer<float> norm(D),scale(128),bias(128),prev(n*D),emb(n*D);
 Buffer<half> cache(n*640);
 randomize(eh,.005f);randomize(wk,.005f);randomize(wv,.005f);randomize(wi,.005f);
 randomize(prev);randomize(emb);randomize(bias,.01f);
 norm.put(vector<float>(D,1.f));scale.put(vector<float>(128,.25f));
 l.kv=cache.p;l.kv_cap=n;
 for(auto key:{"nextn.enorm.weight","nextn.hnorm.weight","attn_norm.weight"})
  l.w[key]={reinterpret_cast<B*>(norm.p),0,D,1,1};
 l.w["indexer.k_norm.weight"]={reinterpret_cast<B*>(scale.p),0,128,1,1};
 l.w["indexer.k_norm.bias"]={reinterpret_cast<B*>(bias.p),0,128,1,1};
 l.w["nextn.eh_proj.weight"]={reinterpret_cast<B*>(eh.p),30,2*D,D,1};
 l.w["attn_k.weight"]={reinterpret_cast<B*>(wk.p),30,D,256,1};
 l.w["attn_v.weight"]={reinterpret_cast<B*>(wv.p),30,D,256,1};
 l.w["indexer.attn_k.weight"]={reinterpret_cast<B*>(wi.p),30,D,128,1};
 CK(cudaMemsetAsync(c.pos,0,sizeof(int),c.s));
 c.plan=0;c.prime(l,prev.p,emb.p);sync(c);
 auto kv=cache.get();
 auto hidden=readback(c.p(19),n*D);
 auto keys=readback(c.p(4),n*256),values=readback(c.p(5),n*256),index=readback(c.p(6),n*128);
 CK(cudaMemsetAsync(cache.p,0xff,cache.n*sizeof(half),c.s));
 c.plan=fast_plan;c.prime(l,prev.p,emb.p);sync(c);
 float worst=error("prime eh",hidden,readback(c.p(19),n*D),1.e-2f);
 worst=max(worst,error("prime K",keys,readback(c.p(4),n*256),1.e-2f));
 worst=max(worst,error("prime V",values,readback(c.p(5),n*256),1.e-2f));
 worst=max(worst,error("prime index",index,readback(c.p(6),n*128),1.e-2f));
 printf("blk.40 BF16 prime vs plan=0 max_abs_err=%g stored KV=%g\n",
        worst,error("prime stored KV",kv,cache.get(),1.e-2f));
}

void convolution(Card& c){
 Buffer<float> q(512*D),k(512*9216),v(512*4608),w(4*R),history(3*R),state(3*R);
 Buffer<float> ref(512*R),got(512*R);
 randomize(q);randomize(k);randomize(v);randomize(w);randomize(history);
 CK(cudaMemcpyAsync(state.p,history.p,3*R*sizeof(float),cudaMemcpyDeviceToDevice,c.s));
 for(int n:{16,32,48,64,128,256,512}){
  convolve<<<66,256,0,c.s>>>(q.p,k.p,v.p,w.p,history.p,nullptr,ref.p,n,false);
  convolve_pre<<<dim3(66,n),256,0,c.s>>>(q.p,k.p,v.p,w.p,state.p,got.p);
  convolve_state<<<66,256,0,c.s>>>(q.p,k.p,v.p,state.p,n);
  sync(c);
  exact("convolution",readback(ref.p,n*R),readback(got.p,n*R));
  exact("convolution history",history.get(),state.get());
 }
 puts("convolution outputs and history bit-exact");
}

void graph(Card& c){
 constexpr int n=64,m=512;
 Buffer<float> x(n*D),router_w(m*D),a(n*m),b(n*256),d(n*m);
 Buffer<bf> bf_w(256*D);
 Buffer<B> q8(m*D/256*272),iq(64*D/256*98);
 Buffer<half> h(16*64);
 randomize(x);randomize(router_w,.01f);randomize(bf_w,.005f);quantize(q8,8);quantize(iq,18);
 vector<int> perm(16);iota(perm.begin(),perm.end(),0);
 Jobs jobs[]={{0,1,0},{0,16,0}};
 CK(cudaMemcpy(c.perm,perm.data(),16*sizeof(int),cudaMemcpyHostToDevice));
 CK(cudaMemcpy(c.jobs,jobs,sizeof(jobs),cudaMemcpyHostToDevice));
 CK(cudaStreamSynchronize(nullptr));
 c.n=n;c.plan=fast_plan;
 auto body=[&](){
  c.mm({reinterpret_cast<B*>(router_w.p),0,D,m,1},x.p,a.p);
  c.mm({reinterpret_cast<B*>(bf_w.p),30,D,256,1},x.p,b.p);
  c.mm({q8.p,8,D,m,1},x.p,d.p);
  c.expert_tc<true>({iq.p,18,D,64,1},c.halfx,h.p);
 };
 // Capture before any cuBLAS warmup. Compare two replays with eager execution.
 Card::Capture capture(c.s);body();capture.finish();
 body();sync(c);
 auto ar=a.get(),br=b.get(),dr=d.get();auto hr=h.get();
 for(int i=0;i<2;i++){
  CK(cudaMemsetAsync(a.p,0xff,a.n*sizeof(float),c.s));
  CK(cudaMemsetAsync(b.p,0xff,b.n*sizeof(float),c.s));
  CK(cudaMemsetAsync(d.p,0xff,d.n*sizeof(float),c.s));
  CK(cudaMemsetAsync(h.p,0xff,h.n*sizeof(half),c.s));
  CK(cudaGraphLaunch(capture.exec,c.s));sync(c);
  exact("graph SGEMM",ar,a.get());exact("graph BF16",br,b.get());
  exact("graph Q8",dr,d.get());exact("graph IQ",hr,h.get());
 }
 puts("graph capture and replay passed");
}
// Optional two-device check for short states, partial chunks and repeated
// relay reuse without host synchronization between planes.
void mirrors(){
 Engine e{};
 e.allocate_relays();
 constexpr size_t cap=Engine::relay_bytes/2;
 const size_t lengths[]={STATE*4,STATE*4,5*cap+17,cap,2*cap+3};
 size_t bytes=accumulate(begin(lengths),end(lengths),size_t(0));
 B *src[2],*dst[2];
 vector<B> input[2];
 for(int g=0;g<2;g++){
  CK(cudaSetDevice(g));
  CK(cudaStreamCreateWithFlags(&e.dev[g].s,cudaStreamNonBlocking));
  src[g]=mem<B>(bytes);dst[g]=mem<B>(bytes);
  input[g].resize(bytes);
  for(auto &b:input[g])b=B(rng());
  CK(cudaMemcpy(src[g],input[g].data(),bytes,cudaMemcpyHostToDevice));
  CK(cudaStreamSynchronize(nullptr));
 }
 for(int g=0;g<2;g++){
  size_t off=0;
  for(auto len:lengths){
   e.sync_state(dst[1-g]+off,1-g,src[g]+off,len);
   off+=len;
  }
 }
 for(int g=0;g<2;g++){CK(cudaSetDevice(g));sync(e.dev[g]);}
 for(int g=0;g<2;g++){
  CK(cudaSetDevice(g));
  exact("relay",input[1-g],readback(dst[g],bytes));
  CK(cudaFree(src[g]));CK(cudaFree(dst[g]));CK(cudaFreeHost(e.relay[g]));
  CK(cudaEventDestroy(e.pulse[g]));
  for(auto ev:e.sync_ev[g])CK(cudaEventDestroy(ev));
  CK(cudaStreamDestroy(e.dev[g].s));
 }
 CK(cudaSetDevice(0));
 puts("bidirectional mirror pipeline bit-exact");
}
} // namespace nano::wave2

int main(int argc,char** argv){
 using namespace nano;
 try{
  if(argc>2||(argc==2&&strcmp(argv[1],"--mirrors")))throw runtime_error("usage: test_wave2 [--mirrors]");
  Card c{};c.init(0);
  wave2::graph(c);
  wave2::dense(c);
  wave2::experts<18,true>(c);wave2::experts<21,true>(c);
  wave2::experts<18,false>(c);wave2::experts<21,false>(c);
  wave2::prime(c);wave2::router(c);wave2::convolution(c);
  if(argc==2)wave2::mirrors();
  puts("Wave 2 passed");
  return 0;
 }catch(const std::exception& e){
  fprintf(stderr,"Wave 2 failed: %s\n",e.what());return 1;
 }
}
