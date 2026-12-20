// Compile as one TU with the production flags. Run only on idle GPUs.
#include "nano.cu"
#include "test_wave4_ref.cuh"
#include <algorithm>
#include <numeric>
#include <random>
#include <cstdio>

namespace nano::wave4 {
mt19937 rng(4096);
void require(bool ok,const string &what){if(!ok)throw runtime_error(what);}
void sync(){CK(cudaGetLastError());CK(cudaDeviceSynchronize());}
template<class T>struct Buffer {
 size_t n;
 T *p;
 explicit Buffer(size_t size):n(size),p(mem<T>(size)){}
 Buffer(const Buffer&)=delete;
 ~Buffer(){cudaFree(p);}
 void put(const vector<T>& v){
  require(v.size()<=n,"overflow");
  CK(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));
 }
 vector<T> get(size_t count=0){
  sync();if(!count)count=n;
  require(count<=n,"read overflow");
  vector<T> v(count);
  CK(cudaMemcpy(v.data(),p,count*sizeof(T),cudaMemcpyDeviceToHost));
  return v;
 }
 void poison(int byte=255){CK(cudaMemset(p,byte,n*sizeof(T)));}
};
template<class T>void exact(const string &name,const vector<T>& a,const vector<T>& b){
 require(a.size()==b.size(),name+" size");
 for(size_t i=0;i<a.size();i++)if(memcmp(&a[i],&b[i],sizeof(T)))
  throw runtime_error(name+" bit mismatch at "+to_string(i));
}
template<class Fn>float time_us(Fn fn,int runs){
 cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
 fn();sync();
 CK(cudaEventRecord(a));
 for(int i=0;i<runs;i++)fn();
 CK(cudaEventRecord(b));CK(cudaEventSynchronize(b));CK(cudaGetLastError());
 float ms;CK(cudaEventElapsedTime(&ms,a,b));
 CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));
 return ms*1000/runs;
}
template<class A,class B>void bench(string label,A old,B current,int runs=20){
 float a=time_us(old,runs),b=time_us(current,runs);
 printf("%-37s w3=%9.2f us  w4=%9.2f us  %.3fx\n",label.c_str(),a,b,a/b);
}
float sample(){return uniform_real_distribution<float>(-1,1)(rng);}
void fill(Buffer<float>& b){
 vector<float> v(b.n);generate(v.begin(),v.end(),sample);b.put(v);
}
// Populate even the full-size expert matrices without a host-side mirror.
__global__ void random_blocks(B *w,int bytes,int count,unsigned seed){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=count)return;
 w+=size_t(i)*bytes;
 unsigned state=i*2654435761u+seed;
 for(int j=0;j<bytes/2;j++){
  state=state*1664525u+1013904223u;
  reinterpret_cast<unsigned short*>(w)[j]=state>>16;
 }
 for(int j=0;j<(bytes==272?8:1);j++){
  unsigned short bits=0x0400u+((state+131*j)&1023);
  reinterpret_cast<unsigned short*>(w)[bytes==272?128+j:0]=bits;
 }
}
void quantize(Buffer<B>& b,int bytes){
 require(b.n%bytes==0,"weight size");
 int count=b.n/bytes;
 random_blocks<<<(count+255)/256,256>>>(b.p,bytes,count,rng());
}
vector<int> assignments(int type,bool dispersed){
 // code_16k telemetry / chunks, rounded and balanced to exactly 5120.
 // IQ18 has 508 jobs on 288 experts, IQ21 has 590 on 450.
 constexpr int h18[]={0,62,38,29,23,18,17,15,13,12,11,10,9,9,8,7,227};
 constexpr int h21[]={0,54,50,45,40,36,33,30,25,23,22,19,18,16,14,13,152};
 auto h=type==18?h18:h21;
 vector<int> lengths;
 if(dispersed){
  for(int i=1;i<16;i++)lengths.insert(lengths.end(),h[i],i);
  int extras=(type==18?288:450)-int(lengths.size());
  lengths.insert(lengths.end(),extras,16);
  for(int i=extras;i<h[16];i++)lengths[rng()%40]+=16;
 }else lengths.assign(10,512);
 vector<int> experts(512);iota(experts.begin(),experts.end(),0);
 shuffle(experts.begin(),experts.end(),rng);
 vector<int> ids(5120);int j=0;
 for(size_t e=0;e<lengths.size();e++){
  require(lengths[e]<=512,"duplicate expert");
  for(int i=0;i<lengths[e];i++,j++)ids.at((j%512)*10+j/512)=experts[e];
 }
 require(j==5120,"histogram sum");
 for(int t=0;t<512;t++)shuffle(ids.begin()+10*t,ids.begin()+10*t+10,rng);
 return ids;
}
void jobs_check(const vector<int>& ids,int tile,Buffer<int>& perm,Buffer<Jobs>& jobs){
 auto order=perm.get(ids.size());
 vector<int> sorted(ids.size());iota(sorted.begin(),sorted.end(),0);
 stable_sort(sorted.begin(),sorted.end(),[&](int a,int b){return ids[a]<ids[b];});
 exact("perm",sorted,order);
 vector<Jobs> expected(1);
 for(int i=0;i<int(ids.size());){
  int e=ids[order[i]],len=1;
  while(len<tile&&i+len<int(ids.size())&&ids[order[i+len]]==e)++len;
  expected.push_back({i,len,e});i+=len;
 }
 expected[0]={0,int(expected.size())-1,0};
 auto actual=jobs.get(expected.size());
 require(actual[0].len<=job_cap(int(ids.size()),tile),"job grid overflow");
 exact("expert-contiguous jobs",expected,actual);
}
// Keep Wave 3 decoding and unrolling. Only the intermediate layout and
// batch_jobs input change, just as in the production expert path.
template<bool Wide,bool OutHalf>
__global__ void iq21_w3_sorted(const B* __restrict__ w,const uint4* __restrict__ x,IQOutput<OutHalf>* y,int k,int m,int pitch,int *perm,Jobs* jobs,int cols,bool relu){
 int g=blockIdx.y;
 if(g>=jobs[0].len)return;
 Jobs job=jobs[g+1];
 int h=threadIdx.x/4,l=threadIdx.x%4,r=(blockIdx.x*4+threadIdx.y)*16;
 w+=(size_t(job.expert)*m+r+h)*pitch;
 int idx=job.first+min(h,job.len-1);
 int alt=job.first+min(h+8,job.len-1);
 auto x2=x+(cols==1?perm[alt]/10:alt)*(k/8)+l;
 float d2[4]={};
 x+=(cols==1?perm[idx]/10:idx)*(k/8)+l;
 float d[4]={};
 for(int j=0;j<k/256;j++,w+=110,x+=32,x2+=32){
  #pragma unroll 4
  for(int t=0;t<8;t++){
   uint4 a=ref::iqhalf<21>(w,t,l),b=ref::iqhalf<21>(w+8*pitch,t,l),v=x[t*4];
   m16(d,{a.x,a.y},{b.x,b.y},v.x,v.y);
   m16(d,{a.z,a.w},{b.z,b.w},v.z,v.w);
   if constexpr(Wide)if(job.len>8){
    uint4 q=x2[4*t];
    m16(d2,{a.x,a.y},{b.x,b.y},q.x,q.y);
    m16(d2,{a.z,a.w},{b.z,b.w},q.z,q.w);
   }
  }
 }
 #pragma unroll
 for(int i=0;i<2;i++)if(2*l+i<job.len){
  int ix=job.first+2*l+i;
  int pos=(OutHalf?ix:perm[ix])*m+r+h;
  y[pos]=iq_result<OutHalf>(d[i],relu);y[pos+8]=iq_result<OutHalf>(d[i+2],relu);
 }
 if constexpr(Wide){
  #pragma unroll
  for(int i=0;i<2;i++)if(8+2*l+i<job.len){
   int ix=job.first+8+2*l+i;
   int pos=(OutHalf?ix:perm[ix])*m+r+h;
   y[pos]=iq_result<OutHalf>(d2[i],relu);y[pos+8]=iq_result<OutHalf>(d2[i+2],relu);
  }
 }
}
template<int T>void prefill(){
 constexpr int k=768,m=4096,n=512,slots=n*10,bytes=T==18?98:110;
 constexpr int up_pitch=k/256*bytes,down_pitch=m/256*bytes;
 Buffer<B> up(size_t(512)*m*up_pitch),down(size_t(512)*k*down_pitch);
 quantize(up,bytes);quantize(down,bytes);
 Buffer<float> x(n*k),ref_y(slots*k),y(slots*k);fill(x);
 Buffer<uint4> hx(n*k/8);
 act16<<<n*k/2048,256>>>(x.p,hx.p);
 Buffer<half> a(slots*m),b(slots*m);
 Buffer<int> ids(slots),perm(slots);
 Buffer<Jobs> old(slots+1),jobs(slots+1);
 Card c{};c.n=n;c.perm=perm.p;c.jobs=jobs.p;
 for(bool dispersed:{false,true}){
  auto v=assignments(T,dispersed);ids.put(v);
  group_ids<<<1,512>>>(ids.p,perm.p,slots);
  for(int tile:{8,16,32}){
   c.plan=tile==32?12|Card::LargeTile:(tile==16?12:4);
   auto prep=[&](){batch_jobs<<<1,256>>>(ids.p,perm.p,jobs.p,slots,tile);};
   prep();jobs_check(v,tile,perm,jobs);
   prep();jobs_check(v,tile,perm,jobs);
   // Even for 32 assignments compare to the independent 16-wide
   // kernel. Both layouts keep the sorted row order across jobs.
   int ref_tile=min(16,tile);
   auto ref_prep=[&](){ref::batch_jobs<<<1,256>>>(ids.p,perm.p,old.p,slots,ref_tile);};
   ref_prep();
   auto run=[&](auto width){
    constexpr bool wide=decltype(width)::value;
    int cap=job_cap(slots,ref_tile);
    auto up0=[&](){ref::iqmma<T,wide,true><<<dim3(m/64,cap),dim3(32,4)>>>(
       up.p,hx.p,a.p,k,m,up_pitch,perm.p,old.p,1,true);};
    auto down0=[&](){ref::iqmma<T,wide,false><<<dim3(k/64,cap),dim3(32,4)>>>(
       down.p,reinterpret_cast<uint4*>(a.p),ref_y.p,m,k,down_pitch,perm.p,old.p,10,false);};
    string label="IQ"+to_string(T)+(dispersed?" code_16k ":" concentrated ");
    a.poison();ref_y.poison();up0();down0();
    auto previous=a.get();auto expected=ref_y.get();auto order=perm.get();
    float base_up=0,base_down=0;
    if(wide){
     bench(label+"jobs",ref_prep,prep);
     base_up=time_us(up0,5);base_down=time_us(down0,5);
    }
    auto variant=[&](string name,auto sorted_w3){
     auto up1=[&](){
      if constexpr(decltype(sorted_w3)::value)
       iq21_w3_sorted<wide,true><<<dim3(m/64,cap),dim3(32,4)>>>(
          up.p,hx.p,b.p,k,m,up_pitch,perm.p,jobs.p,1,true);
      else c.expert_tc<true>({up.p,T,k,m,512},hx.p,b.p);
     };
     auto down1=[&](){
      auto input=reinterpret_cast<const uint4*>(b.p);
      if constexpr(decltype(sorted_w3)::value)
       iq21_w3_sorted<wide,false><<<dim3(k/64,cap),dim3(32,4)>>>(
          down.p,input,y.p,m,k,down_pitch,perm.p,jobs.p,10,false);
      else c.expert_tc<false>({down.p,T,m,k,512},input,y.p);
     };
     b.poison(0);y.poison(0);up1();down1();
     auto current=b.get();
     string test=label+name+" tile="+to_string(tile);
     for(int i=0;i<slots;i++)if(memcmp(previous.data()+order[i]*m,current.data()+i*m,m*sizeof(half)))
      throw runtime_error(test+" up slot "+to_string(i));
     exact(test+" down",expected,y.get());
     if(wide){
      auto report=[&](string op,float base,float us){
       printf("%-37s w3=%9.2f us  w4=%9.2f us  %.3fx\n",(label+op+" "+name).c_str(),base,us,base/us);
      };
      report("up",base_up,time_us(up1,5));
      report("down",base_down,time_us(down1,5));
     }
    };
    variant(T==18?"v2_preload_prod":"iq21_preload_prod",false_type{});
    if constexpr(T==21)if(tile<=16)variant("iq21_w3_sorted",true_type{});
   };
   if(tile>=16)run(true_type{});else run(false_type{});
  }
 }
 auto check_jobs=[&](const vector<int>& v){
  int count=int(v.size());
  ids.put(v);group_ids<<<1,512>>>(ids.p,perm.p,count);
  for(int tile:{8,16,32}){
   batch_jobs<<<1,256>>>(ids.p,perm.p,jobs.p,count,tile);
   jobs_check(v,tile,perm,jobs);
  }
 };
 // Tight for all three tile sizes: 511 singletons and one long run.
 for(int count:{160,512,513,520,528,544,5120}){
  vector<int> v(count);
  iota(v.begin(),v.begin()+min(512,count),0);
  check_jobs(v);
 }
 check_jobs(vector<int>(slots,511));
 // Adjacent full tiles and tails on both sides of the second-panel cutoff.
 for(int tail:{8,9}){
  vector<int> v;
  int full=(slots-512*tail)/16;
  for(int e=0;e<512;e++)v.insert(v.end(),tail+16*(e<full),e);
  check_jobs(v);
 }
}

// Diagnostic only. Reassociation is deliberately excluded from production.
template<int T> __global__ void factored(const B *w,const float *x,F y,int k,int pitch){
 int row=blockIdx.x*4+threadIdx.y;
 w+=size_t(row)*pitch;
 float v=0;
 for(int j=threadIdx.x*8;j<k;j+=256){
  float a[8],sub=0,scale=iq_codes<T,false>(w,j,a);
  dot8(sub,a,x+j);v+=scale*sub;
 }
 v=ws(v);if(!threadIdx.x)y[row]=v;
}
template<int T>void decode_iq(){
 for(int cols:{1,10}){
  int k=cols==1?768:4096,m=cols==1?4096:768,pitch=k/256*(T==18?98:110);
  Buffer<B> w(20*m*pitch);quantize(w,T==18?98:110);
  Buffer<float> x(20*k),a(20*m),b(20*m);fill(x);
  Buffer<int> ids(20);Buffer<PairList> desc(1);
  dim3 block(32,4),grid(m/4,20);
  string label="IQ"+to_string(T)+" k="+to_string(k);
  for(int shared:{0,4,10}){
   vector<int> v(20);iota(v.begin(),v.end(),0);
   for(int i=0;i<shared;i++)v[10+i]=9-i;
   ids.put(v);pair_jobs<<<1,32>>>(ids.p,desc.p);
   require(desc.get()[0].count==20-shared,"pair count");
   auto old=[&](){ref::together<T><<<grid,block>>>(w.p,x.p,a.p,k,m,pitch,desc.p,cols,cols==1);};
   auto now=[&](){together<T><<<grid,block>>>(w.p,x.p,b.p,k,m,pitch,desc.p,cols,cols==1);};
   a.poison();b.poison(0);old();now();exact(label+" together",a.get(),b.get());
   if(shared==4)bench(label+" together",old,now);
  }
  auto old=[&](){ref::gemv<T,1><<<m/4,block>>>(w.p,x.p,a.p,k,m,pitch,nullptr,0,false);};
  auto now=[&](){gemv<T,1><<<m/4,block>>>(w.p,x.p,b.p,k,m,pitch,nullptr,0,false);};
  auto probe=[&](){factored<T><<<m/4,block>>>(w.p,x.p,b.p,k,pitch);};
  old();now();auto expected=a.get(m);exact(label+" gemv",expected,b.get(m));
  bench(label+" gemv",old,now);
  probe();auto alternate=b.get(m);
  float absmax=0,relmax=0;
  for(int i=0;i<m;i++){
   float e=fabsf(expected[i]-alternate[i]);
   require(isfinite(e),"nonfinite factored result");
   absmax=max(absmax,e);relmax=max(relmax,e/max(1.e-30f,fabsf(expected[i])));
  }
  printf("  experimental factored dot only: %.2f us max_abs=%g max_rel=%g\n",
         time_us(probe,20),absmax,relmax);
 }
}
template<int N,int M>void projections(){
 constexpr int gdp[]={3072,9216,4608,24,72,1536},mqa[]={4096,256,256,128},prime[]={256,256,128};
 const int *rows=M==6?gdp:M==4?mqa:prime;
 int total=accumulate(rows,rows+M,0),pitch=D/256*272;
 Buffer<B> w(size_t(total)*pitch);quantize(w,272);
 Buffer<float> x(N*D),a(total*N),b(total*N);fill(x);
 Projections<M> ga{},gb{};int start=0;
 for(int i=0;i<M;i++){
  W mat{w.p+start*pitch,8,D,rows[i],1};
  ga.mat[i]={mat,a.p+start*N};gb.mat[i]={mat,b.p+start*N};start+=rows[i];
 }
 auto old=[&](){ref::gemv8_fused<N,M><<<total/4,dim3(32,4)>>>(ga,x.p);};
 auto now=[&](){gemv8_fused<N,M><<<total/4,dim3(32,4)>>>(gb,x.p);};
 string label="gemv8_fused<"+to_string(N)+","+to_string(M)+">";
 a.poison();b.poison(0);old();now();exact(label,a.get(),b.get());bench(label,old,now);
}
template<int N>void vocabulary(){
 constexpr int pitch=D/256*272,rows=V/2;
 Buffer<B> w(size_t(rows)*pitch);quantize(w,272);
 Buffer<float> x(N*D),logits(rows*N),partial(rows*N);fill(x);
 Buffer<Predictions> a(1),b(1);
 Card c{};c.logits=partial.p;c.pred=b.p;c.chosen=b.p->ids;c.vals=b.p->vals;
 int m=rows;
 auto old=[&](){
  ref::gemv<8,N><<<(m+3)/4,dim3(32,4)>>>(w.p,x.p,logits.p,D,m,pitch,nullptr,0,false);
  pick<<<N,1024>>>(logits.p,a.p->ids,a.p->vals,m);
 };
 auto now=[&](){c.predict({w.p,8,D,m,1},x.p,N);};
 auto compare=[&](int id=-1){
  a.poison();b.poison(0);old();now();
  auto lhs=a.get()[0],rhs=b.get()[0];
  for(int t=0;t<N;t++){
   require(lhs.ids[t]==rhs.ids[t]&&!memcmp(lhs.vals+t,rhs.vals+t,sizeof(float)),"argmax mismatch");
   if(id>=0)require(rhs.ids[t]==id,"argmax sentinel or tie");
   bool valid=true;
   try{Engine::validate(rhs.ids[t],rhs.vals[t]);}catch(const runtime_error&){valid=false;}
   require(valid==(id!=V),"argmax validation");
  }
 };
 compare();bench("vocab_argmax N="+to_string(N),old,now,8);
 // Ragged last CTA, negative tied maxima in different CTAs/warps, NaN row.
 m=2051;
 vector<B> data(size_t(m)*pitch);
 for(int j=0;j<m;j++){
  B* p=data.data()+j*pitch;
  p[0]=B((j==31||j==32||j==2050)?-1:-3);
  unsigned short scale=j==0?0x7e00:0x3c00;
  memcpy(p+256,&scale,2);
 }
 w.put(data);x.put(vector<float>(N*D,1.f));compare(31);
 x.put(vector<float>(N*D,numeric_limits<float>::quiet_NaN()));compare(V);
 x.put(vector<float>(N*D,0.f));compare(1);
}
template<int N>void index_and_select(){
 Buffer<uint2> keys(C*32);
 vector<uint2> packed(keys.n);
 auto pair=[](){half2 h=__floats2half2_rn(sample(),sample());unsigned x;memcpy(&x,&h,4);return x;};
 for(auto &v:packed)v=make_uint2(pair(),pair());
 keys.put(packed);
 Buffer<float> q(N*512),w(N*4),a(N*C),b(N*C);fill(q);fill(w);
 Buffer<int> pos(1),old_ids(N*2048),ids(N*2048),long_ids(N*2048);
 Buffer<ref::DecodeSelection> old_work(N);Buffer<DecodeSelection> work(N);
 for(int stride:{16384,32768,C}){
  string label=" N="+to_string(N)+" stride="+to_string(stride);
  int offset=N==1?1:0;
  auto old=[&](){ref::index_decode<N><<<stride/4,dim3(32,4)>>>(keys.p,q.p,w.p,a.p,pos.p,offset,stride);};
  auto now=[&](){index_decode<N><<<stride/(4*KeysPerWarp),dim3(32,4)>>>(keys.p,q.p,w.p,b.p,pos.p,offset,stride);};
  auto sel0=[&](){ref::select_decode(b.p,old_ids.p,old_work.p,pos.p,offset,stride,N,nullptr);};
  auto sel1=[&](){select_decode(b.p,ids.p,work.p,pos.p,offset,stride,N,nullptr);};
  for(int pattern=0;pattern<6;pattern++){
   int length=stride-pattern;
   pos.put({length-offset-N});
   a.poison();b.poison();old();now();
   exact("index"+label,a.get(N*stride),b.get(N*stride));
   if(pattern){
    vector<float> v(N*stride);
    for(int t=0;t<N;t++)for(int j=0;j<stride;j++){
     float z=pattern==1?sample():pattern==2?float(int(rng()%17)-8):
             pattern==3?((j&1)?-0.f:0.f):pattern==4?1.f:nextafterf(1.f,2.f);
     if(pattern==5&&j%5)z=1.f;
     v[t*stride+j]=j>=length-N+t+1?1.e20f:z;
    }
    b.put(v);
   }
   old_ids.poison();ids.poison(0);long_ids.poison(0x7f);
   sel0();sel1();
   select_long<<<N,256>>>(b.p,long_ids.p,offset+1,stride,pos.p);
   auto result=ids.get();
   exact("select vs W3"+label,old_ids.get(),result);
   exact("select vs long"+label,long_ids.get(),result);
   if(!pattern){
    bench("index_decode"+label,old,now);
    bench("select_decode"+label,sel0,sel1);
   }
  }
 }
}

// Exercise the actual cross-device event, both graph caches, pinned buffers
// and direct fallback. Fixed weights make the exact winning scores known.
void dual(){
 int devices;CK(cudaGetDeviceCount(&devices));
 if(devices<2){puts("SKIP dual_output requires two devices");return;}
 Engine e{};
 constexpr int pitch=D/256*272;
 for(int g=0;g<2;g++){
  auto &c=e.dev[g];c.init(g);
  auto w=mem<B>(size_t(V/2)*pitch);
  CK(cudaMemsetAsync(w,0,size_t(V/2)*pitch,c.s));
  vector<B> row(pitch);row[g]=2;row[257]=0x3c;
  CK(cudaMemcpyAsync(w+(17+g)*pitch,row.data(),pitch,cudaMemcpyHostToDevice,c.s));
  CK(cudaStreamSynchronize(c.s));
  e.root[g].w["output.weight"]={w,8,D,V/2,1};
 }
 CK(cudaHostAlloc(&e.host,8*D*sizeof(float),cudaHostAllocPortable));
 CK(cudaHostAlloc(&e.staging,2*sizeof(Predictions),cudaHostAllocPortable));
 CK(cudaEventCreateWithFlags(&e.hid_ready,cudaEventDisableTiming));
 Buffer<float> seq(8*D);e.seq=seq.p;
 auto &c=e.dev[1];
 for(int pass=0;pass<3;pass++){
  for(int mode=0;mode<7;mode++){
   int n=mode==4?2:mode==6?4:1;
   F hidden=mode==2?e.seq:mode==3?e.seq+D:mode==1?c.hid+D:mode==5?c.hid+3*D:c.hid;
   vector<float> x(n*D);
   for(int t=0;t<n;t++){x[t*D]=1+((pass+t)%3);x[t*D+1]=2;}
   CK(cudaMemcpyAsync(hidden,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice,c.s));
   int ids[8];float vals[8];
   e.dual_output(hidden,n,ids,vals);
   for(int t=0;t<n;t++){
    bool upper=x[t*D]>2;
    require(ids[t]==(upper?V/2+17:18)&&vals[t]==(upper?6.f:4.f),"dual_output replay");
   }
  }
  require(c.graphs.size()==5&&e.dev[0].graphs.size()==2,"output graph keys");
  if(pass==1)e.invalidate_graphs();
 }
 e.invalidate_graphs();CK(cudaEventDestroy(e.hid_ready));
 CK(cudaFreeHost(e.host));CK(cudaFreeHost(e.staging));
 for(int g=0;g<2;g++){CK(cudaSetDevice(g));CK(cudaFree(e.root[g]("output").p));}
 puts("dual_output replay, invalidation, ties, direct and four-row fallback passed");
}
} // namespace nano::wave4
int main(){
 using namespace nano::wave4;
 using std::runtime_error;using std::string;
 try{
  unsetenv("QALT_NO_GRAPH");
  CK(cudaSetDevice(0));
  prefill<18>();prefill<21>();
  projections<1,3>();projections<2,3>();projections<1,4>();projections<2,4>();
  projections<1,6>();projections<2,6>();
  decode_iq<18>();decode_iq<21>();
  vocabulary<1>();vocabulary<2>();
  index_and_select<1>();index_and_select<2>();
  dual();
  puts("Wave 4 passed");return 0;
 }catch(const std::exception &ex){
  fprintf(stderr,"Wave 4 failed: %s\n",ex.what());return 1;
 }
}
