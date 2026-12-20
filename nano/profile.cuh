// Included inside namespace nano. The engine and profiler have one host caller.
#pragma once
#ifdef NANO_PROFILE
namespace prof {
#define NANO_PHASES(X) \
 X(embed) X(norms_mix) X(gdp_proj) X(gdp_conv_l2) X(gdp_delta_gate) X(gdp_out) \
 X(mqa_proj_kv) X(mqa_index_score) X(mqa_select) X(sel_hist) X(sel_thresh) \
 X(sel_compact) X(sel_sort) X(mqa_attn) X(mqa_out) X(moe_router_prep) \
 X(moe_iq18_up) X(moe_iq18_down) X(moe_iq21_up) X(moe_iq21_down) X(moe_mxfp4) \
 X(moe_merge_up) X(shared_dense_ffn) X(mtp_prime) X(mtp_head_rest) \
 X(dual_out_gpu1_proj) X(dual_out_gpu1_pick) X(dual_out_gpu0_h2d) \
 X(dual_out_gpu0_proj) X(dual_out_gpu0_pick) X(pcie_transfer) \
 X(graph_gdp) X(graph_mqa) X(graph_experts) X(graph_layer) X(graph_mtp_head) \
 X(graph_mtp_prime) X(graph_dual_output) X(graph_other) X(graph_launch) X(prefill_total) X(refresh) \
 X(target_total) X(target_body) X(dual_output_target) X(dual_output_draft) X(undo) X(draft_total)
#define NP_ENUM(p) p,
enum Phase { NANO_PHASES(NP_ENUM) phase_count };
#undef NP_ENUM
#define NP_NAME(p) #p,
static constexpr const char *names[]={NANO_PHASES(NP_NAME)};
#undef NP_NAME
#undef NANO_PHASES

struct Stat { double gpu_ms[2]{},cpu_us=0; long long calls[2]{},cpu_calls=0; };
struct JobsStats {
 long long job_len_hist[17]{},jobs=0,assignments=0,unique_sum=0,chunks=0;
};
struct Summary {
 Stat stats[phase_count];
 JobsStats iq[2];
 long long pair_hist[21]{},pair_sum=0,pairs=0,dropped=0;
};
static Summary data;
static bool enabled=false,telemetry_mode=false,capturing=false;
struct CaptureGuard {
 CaptureGuard(){capturing=true;}
 ~CaptureGuard(){capturing=false;}
};
struct Cpu {
 using Clock=std::chrono::steady_clock;
 Phase phase;
 bool active=enabled;
 Clock::time_point start;
 explicit Cpu(Phase p):phase(p){if(active)start=Clock::now();}
 void stop(){
  if(!active)return;
  double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
  auto charge=[&](Phase p){
   data.stats[p].cpu_us+=us;
   ++data.stats[p].cpu_calls;
  };
  charge(phase);
  if(phase>=graph_gdp&&phase<=graph_other)charge(graph_launch);
  active=false;
 }
 ~Cpu(){stop();}
};

struct Pair {
 cudaEvent_t begin=nullptr,end=nullptr;
 Phase phase;
 bool closed=false,failed=false;
};
struct Pool {
 static constexpr int capacity=16384;
 Pair events[capacity];
 int head=0,size=0,depth=0;
 cudaStream_t stream=nullptr;
 void init(){
  for(auto &ev:events){
   if(!ev.begin)CK(cudaEventCreateWithFlags(&ev.begin,cudaEventDefault));
   if(!ev.end)CK(cudaEventCreateWithFlags(&ev.end,cudaEventDefault));
  }
 }
 // Single ordered stream per device. Reclaim only a completed prefix.
 // Nested spans reserve the outer pair first, so never recycle an open pair.
 void drain(int gpu){
  while(size){
   auto &ev=events[head];
   if(!ev.closed)break;
   if(!ev.failed){
    float ms;
    auto result=cudaEventElapsedTime(&ms,ev.begin,ev.end);
    if(result==cudaErrorNotReady)break;
    CK(result);
    auto &stat=data.stats[ev.phase];
    stat.gpu_ms[gpu]+=ms;
    ++stat.calls[gpu];
   }
   head=(head+1)%capacity;
   --size;
  }
 }
};
static Pool pools[2];
struct DeviceGuard {
 int saved;
 DeviceGuard(){CK(cudaGetDevice(&saved));}
 ~DeviceGuard(){cudaSetDevice(saved);}
};
static void configure(bool on,bool telemetry){
 if(on&&!enabled){
  DeviceGuard guard;
  for(int g=0;g<2;++g){
   CK(cudaSetDevice(g));
   if(!pools[g].events[Pool::capacity-1].end)pools[g].init();
  }
 }
 enabled=on;
 telemetry_mode=telemetry;
}
static void drain(bool flush=false){
 if(!pools[0].size&&!pools[1].size)return;
 DeviceGuard guard;
 for(int g=0;g<2;++g){
  auto &pool=pools[g];
  if(!pool.size)continue;
  CK(cudaSetDevice(g));
  if(flush)CK(cudaStreamSynchronize(pool.stream));
  pool.drain(g);
  if(flush&&pool.size)throw runtime_error("unfinished profile span");
 }
}
struct Gpu {
 int gpu;
 Pair *event=nullptr;
 explicit Gpu(int g,cudaStream_t stream,Phase phase):gpu(g){
  if(!enabled||capturing)return;
  auto &pool=pools[g];
  // Norms within a larger projection or merge are charged to that phase.
  if(phase==norms_mix&&pool.depth)return;
  pool.stream=stream;
  start(phase);
 }
 void start(Phase phase){
  auto &pool=pools[gpu];
  if(pool.size==Pool::capacity)pool.drain(gpu);
  if(pool.size==Pool::capacity){++data.dropped;return;}
  auto &ev=pool.events[(pool.head+pool.size)%Pool::capacity];
  CK(cudaEventRecord(ev.begin,pool.stream));
  ev.phase=phase;
  ev.closed=false;
  ++pool.size;
  ++pool.depth;
  event=&ev;
 }
 void stop(){
  if(!event)return;
  auto &pool=pools[gpu];
  event->failed=cudaEventRecord(event->end,pool.stream)!=cudaSuccess;
  if(event->failed)++data.dropped;
  event->closed=true;
  --pool.depth;
  event=nullptr;
 }
 void next(Phase phase){
  if(!enabled||capturing||(event&&event->phase==phase))return;
  stop();
  start(phase);
 }
 ~Gpu(){stop();}
};
static Phase output_proj(int g){return g?dual_out_gpu1_proj:dual_out_gpu0_proj;}
static Phase output_pick(int g){return g?dual_out_gpu1_pick:dual_out_gpu0_pick;}
static Phase expert(int t,bool up){
 if(t==18)return up?moe_iq18_up:moe_iq18_down;
 if(t==21)return up?moe_iq21_up:moe_iq21_down;
 return moe_mxfp4;
}
static Phase graph(int key){
 // Undo the negative context bank encoding from Card::run_context.
 if(key<0)key=(-key)%4000;
 if(key>=1000&&key<1200)return graph_gdp;
 if(key>=2000&&key<2200)return graph_experts;
 if(key>=2400&&key<2410)return graph_mtp_prime;
 if(key>=2500&&key<=2504)return graph_dual_output;
 if(key>=3000&&key<3200)return graph_mqa;
 if((key>=3200&&key<3400)||(key>0&&key<100))return graph_layer;
 if(key>=100&&key<200)return graph_mtp_head;
 return graph_other;
}

// Descriptors are overwritten by the next layer. Only the separate telemetry
// pass reads them back. Count one job list per distinct precision per layer.
template<class Job>
static void sample_jobs(Job *jobs,int n,int up,int down,cudaStream_t stream){
 if(!telemetry_mode||capturing)return;
 vector<Job> host(n+1);
 CK(cudaMemcpyAsync(host.data(),jobs,host.size()*sizeof(Job),cudaMemcpyDeviceToHost,stream));
 CK(cudaStreamSynchronize(stream));
 int count=host[0].len;
 if(count<1||count>n)throw runtime_error("invalid job count");
 for(int t:{18,21}){
  if(t!=up&&t!=down)continue;
  auto &stats=data.iq[t==21];
  bool seen[512]={};
  ++stats.chunks;
  for(int i=1;i<=count;++i){
   auto job=host[i];
   if(job.len<1||job.len>16||unsigned(job.expert)>=512)throw runtime_error("invalid job");
   ++stats.job_len_hist[job.len];
   ++stats.jobs;
   stats.assignments+=job.len;
   if(!seen[job.expert]){seen[job.expert]=true;++stats.unique_sum;}
  }
 }
}
static void sample_pair(int *ptr,cudaStream_t stream){
 if(!telemetry_mode||capturing)return;
 int count;
 CK(cudaMemcpyAsync(&count,ptr,sizeof(count),cudaMemcpyDeviceToHost,stream));
 CK(cudaStreamSynchronize(stream));
 if(count<10||count>20)throw runtime_error("invalid pair count");
 ++data.pair_hist[count];
 ++data.pairs;
 data.pair_sum+=count;
}
template<size_t N>static void histogram(ostringstream &out,const long long (&bins)[N]){
 out<<"[";
 for(size_t i=0;i<N;i++)out<<(i?",":"")<<bins[i];
 out<<"]";
}
static string summary(int window,bool local,int recurrent,int mqa){
 ostringstream out;
 out.imbue(locale::classic());
 out.precision(10);
 out<<"{\"dropped\":"<<data.dropped<<",\"phases\":{";
 bool comma=false;
 for(int i=0;i<phase_count;i++){
  auto &a=data.stats[i];
  if(!a.cpu_calls&&!a.calls[0]&&!a.calls[1])continue;
  out<<(comma?",":"")<<"\""<<names[i]<<"\":{\"gpu_ms\":["<<a.gpu_ms[0]<<","<<a.gpu_ms[1]
     <<"],\"calls\":["<<a.calls[0]<<","<<a.calls[1]<<"],\"cpu_us\":"<<a.cpu_us
     <<",\"cpu_calls\":"<<a.cpu_calls<<"}";
  comma=true;
 }
 out<<"},\"mirror\":{\"mirror_window\":"<<window<<",\"localKV\":"<<(local?"true":"false")
    <<",\"selected\":"<<recurrent+mqa<<",\"recurrent\":"<<recurrent<<",\"mqa\":"<<mqa<<"}";
 for(int i=0;i<2;i++){
  const auto &a=data.iq[i];
  out<<",\"iq"<<(i?21:18)<<"\":{\"job_len_hist\":";
  histogram(out,a.job_len_hist);
  out<<",\"jobs\":"<<a.jobs<<",\"assignments\":"<<a.assignments
     <<",\"unique_experts_sum\":"<<a.unique_sum<<",\"unique_experts_count\":"<<a.chunks<<"}";
 }
 out<<",\"pair_list\":{\"count_hist\":";
 histogram(out,data.pair_hist);
 out<<",\"samples\":"<<data.pairs<<",\"average\":"<<(data.pairs?double(data.pair_sum)/data.pairs:0)<<"}}";
 return out.str();
}
} // namespace prof
#define NP_GPU(var,g,s,p) prof::Gpu var(g,s,prof::p)
#define NP_NEXT(var,p) var.next(prof::p)
#define NP_CPU(var,p) prof::Cpu var(prof::p)
#define NP_STOP(var) var.stop()
#define NP_DRAIN() prof::drain()
#else
#define NP_GPU(...)
#define NP_NEXT(...)
#define NP_CPU(...)
#define NP_STOP(...)
#define NP_DRAIN()
#endif
