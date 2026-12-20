 // Keep prefill on the original partitions. For routed decode layers
 // run attention + shared FFN on the opposite card alongside the experts.
 // Copy the small, non-routed bridge layers too when there is headroom.
 bool overlap=false,mirrored=false;
 Layer twin[40];
 F relay[2],wire[2];
 // Once state mirroring has drained, up to 40 layer boundaries use
 // 3 streams x 2 rows. Routed layers each own two 2-row FP32 slots.
 static constexpr int boundary_slots=40;
 static constexpr int route_base=boundary_slots*6*D;
 int slot;
 cudaEvent_t pulse[2];
 // Destination-side completion events for each half of the incoming relay.
 cudaEvent_t sync_ev[2][2];
 int sync_part[2]={};
 static constexpr size_t relay_bytes=96*6*D*sizeof(float);
 static_assert((route_base+40*4*D)*sizeof(float)<=relay_bytes);
 // A 32K input still needs room for the answer on its KV owner.
 static constexpr int base_window=36864,max_window=40960;
 int mirror_window=base_window;
 bool localKV=false;
 // Keep one KV owner throughout requests that may exceed the replica.
 // Unknown limits (direct C callers) keep attention on the original card.
 int high_water=C;
 // A short request cannot address the second half of the trunk or MTP
 // KV planes. Reuse those tails for additional read-only dense replicas
 // and their private state. The original tensors always remain resident.
 static constexpr int short_limit=131072;
 bool borrowed[40]={},short_run=false,replicas_ready=false;
 struct Slice {B *p;size_t left;};
 struct Pool {
  vector<Slice> slices;
  B* take(size_t bytes){
   size_t n=(bytes+255)&~size_t(255);
   Slice *best=nullptr;
   for(auto &r:slices)if(r.left>=n&&(!best||r.left<best->left))best=&r;
   if(!best)return nullptr;
   B *out=best->p;best->p+=n;best->left-=n;return out;
  }
 };
 void plan_short_replicas(){
  if constexpr(C<=short_limit)return;
  if(getenv("QALT_NO_KV_REUSE"))return;
  Pool pool[2];
  for(int i=0;i<40+int(mtp);++i){
   auto &l=blocks[i];if(!l.kv)continue;
   auto &parts=pool[i<20?0:1].slices;
   auto add=[&](void* ptr,size_t bytes){
    parts.push_back({static_cast<B*>(ptr)+short_limit*bytes,(C-short_limit)*bytes});
   };
   KV kv=l.planes();add(kv.k,512);add(kv.v,512);add(kv.ik,256);
  }
  // Trial allocation per layer. Never enable a partially backed replica.
  for(int pass=0;pass<2;pass++)for(int i=3;i<38;i++){
   if(selected[i]||int(!blocks[i].w.count("hc_moe_read.weight"))!=pass)continue;
   int g=1-i/20;Pool trial=pool[g];Layer d;
   if(blocks[i].st){
    d.st=reinterpret_cast<F>(trial.take(STATE*sizeof(float)));
    d.back=reinterpret_cast<F>(trial.take(STATE*sizeof(float)));
    if(!d.st||!d.back)continue;
   }else{
    d.kv=reinterpret_cast<half*>(trial.take(mirror_window*640*sizeof(half)));
    if(!d.kv)continue;
    d.kv_cap=mirror_window;
   }
   bool ok=true;
   for(auto &kv:blocks[i].w)if(dense_param(kv.first)){
    W w=kv.second;w.p=trial.take(sizes[i].at(kv.first));
    if(!w.p){ok=false;break;}
    d.w[kv.first]=w;
   }
   if(ok){pool[g]=std::move(trial);twin[i]=std::move(d);borrowed[i]=true;}
  }
 }
 void restore_short_replicas(){
  // Populate only on the first short decode after a long request. CUDA
  // graphs retain the same pointers. refresh() separately syncs KV/state.
  if(replicas_ready)return;
  // Crossing profiles changes tensor ownership. Drain both streams before
  // reusing a KV tail and never replay a graph from a different layout.
  invalidate_graphs();
  for(int i=0;i<40;i++)if(borrowed[i]){
   int g=1-i/20;CK(cudaSetDevice(g));
   auto &t=twin[i];
   if(t.st){
    CK(cudaMemsetAsync(t.st,0,STATE*sizeof(float),dev[g].s));
    CK(cudaMemsetAsync(t.back,0,STATE*sizeof(float),dev[g].s));
   }else CK(cudaMemsetAsync(t.kv,0,size_t(t.kv_cap)*640*sizeof(half),dev[g].s));
   for(auto &kv:t.w){
    auto src=blocks[i].w.at(kv.first).p;
    CK(cudaMemcpyPeerAsync(kv.second.p,g,src,1-g,sizes[i].at(kv.first),dev[g].s));
   }
  }
  for(int g=0;g<2;g++){CK(cudaSetDevice(g));CK(cudaStreamSynchronize(dev[g].s));}
  replicas_ready=true;
 }
 void note_kv_write(int end){
  if constexpr(C>short_limit)if(end>short_limit){
   if(mirrored&&short_run)throw runtime_error("decode exceeds reserved context");
   if(replicas_ready)invalidate_graphs();
   replicas_ready=false;
  }
 }
 bool selected[40]={},parallel_ok=false;
 bool eligible(int i){return i>=0&&i<40&&selected[i];}
 static bool dense_param(const string& k){
  return k.find("_exps.")==string::npos&&k.find("latent_")==string::npos&&
    k.find("ffn_gate_inp")==string::npos&&k.find("ffn_routed_norm")==string::npos&&k.find("exp_probs")==string::npos;
 }
 bool remote(int i){return (eligible(i)||(short_run&&borrowed[i]))&&(blocks[i].st||localKV);}
 void allocate_relays(){
  for(int g=0;g<2;g++){
   CK(cudaSetDevice(g));
   CK(cudaHostAlloc(&relay[g],relay_bytes,cudaHostAllocPortable|cudaHostAllocMapped));
   CK(cudaHostGetDevicePointer(&wire[g],relay[g],0));
   CK(cudaEventCreateWithFlags(&pulse[g],cudaEventDisableTiming));
   for(auto &ev:sync_ev[g])CK(cudaEventCreateWithFlags(&ev,cudaEventDisableTiming));
  }
 }
 void prepare_mirrors(){
  if(!overlap)return;
  // Keep space for graph instances, prefix snapshots and desktop use.
  size_t budget[2];
  for(int g=0;g<2;g++){
   size_t total,free_bytes;CK(cudaSetDevice(g));CK(cudaMemGetInfo(&free_bytes,&total));
   const size_t guard=448ull<<20;
   budget[g]=free_bytes>guard?free_bytes-guard:0;
  }
  // Preserve the base selection before spending any memory on a longer KV.
  size_t extra[2]={};
  bool all_fit=true;
  // Recurrent MoE, then attention MoE, then intervening dense layers.
  for(int stage=0;stage<3;stage++)for(int i=3;i<38;i++){
   bool routed=blocks[i].w.count("hc_moe_read.weight");
   if((routed?(blocks[i].st?0:1):2)!=stage)continue;
   int g=1-i/20;
   size_t need=blocks[i].st?2*STATE*sizeof(float):base_window*640*sizeof(half);
   for(auto &kv:sizes[i])if(dense_param(kv.first))need+=kv.second;
   if(need<=budget[g]){
    selected[i]=true;budget[g]-=need;
    if(!blocks[i].st)extra[g]+=(max_window-base_window)*640*sizeof(half);
    if(routed)parallel_ok=true;
   }else all_fit=false;
  }
  if(!parallel_ok){CK(cudaSetDevice(1));return;}
  if(all_fit&&extra[0]<=budget[0]&&extra[1]<=budget[1])mirror_window=max_window;
  allocate_relays();
  for(int i=0;i<40;i++)if(eligible(i)){
   auto &d=twin[i];int g=1-i/20;
   CK(cudaSetDevice(g));
   if(blocks[i].st){d.st=mem<float>(STATE);d.back=mem<float>(STATE);}else d.allocate_kv(mirror_window);
   for(auto &kv:blocks[i].w){
    const string &k=kv.first;W w=kv.second;
    if(!dense_param(k))continue;
    auto len=sizes[i].at(k);
    auto p=mem<B>(len);
    CK(cudaMemcpyPeer(p,g,w.p,1-g,len));w.p=p;d.w[k]=w;
   }
  }
  plan_short_replicas();
  CK(cudaSetDevice(1));
 }
 map<string,size_t> sizes[41];
 // Each wait binds to the most recent record, including across calls for
 // separate KV planes. An unrecorded event is initially complete.
 void sync_state(void *out,int dst,const void *in,size_t bytes){
  const int src=1-dst;
  constexpr size_t cap=relay_bytes/2;
  for(size_t off=0;off<bytes;off+=cap){
   // Continue alternating across short recurrent states and KV planes.
   int part=sync_part[src];
   sync_part[src]^=1;
   B *buf=reinterpret_cast<B*>(relay[src])+part*cap;
   auto n=min(bytes-off,cap);
   CK(cudaSetDevice(src));
   CK(cudaStreamWaitEvent(dev[src].s,sync_ev[dst][part],0));
   CK(cudaMemcpyAsync(buf,(const B*)in+off,n,cudaMemcpyDeviceToHost,dev[src].s));
   CK(cudaEventRecord(pulse[src],dev[src].s));
   CK(cudaSetDevice(dst));
   CK(cudaStreamWaitEvent(dev[dst].s,pulse[src],0));
   CK(cudaMemcpyAsync((B*)out+off,buf,n,cudaMemcpyHostToDevice,dev[dst].s));
   CK(cudaEventRecord(sync_ev[dst][part],dev[dst].s));
  }
 }
 void refresh(int count){
  if(mirrored){
   if(localKV&&next+count>mirror_window)throw runtime_error("decode exceeds declared window");
   return;
  }
  NP_CPU(refresh_time,refresh);
  short_run=C>short_limit&&high_water<=short_limit&&next+count<=short_limit;
  if(short_run)restore_short_replicas();
  localKV=high_water<=mirror_window&&next+count<=mirror_window;
  for(int i=0;i<40;i++)if(remote(i)){
   int g=1-i/20;
   CK(cudaSetDevice(g));
   if(blocks[i].st)sync_state(twin[i].st,g,blocks[i].st,STATE*4);
   else if(next){
    KV src=blocks[i].planes(),dst=twin[i].planes();
    sync_state(dst.k,g,src.k,size_t(next)*256*sizeof(half));
    sync_state(dst.v,g,src.v,size_t(next)*256*sizeof(half));
    sync_state(dst.ik,g,src.ik,size_t(next)*32*sizeof(uint2));
   }
  }
  // Decode transfers use the entire relay again.
  for(int g=0;g<2;g++){CK(cudaSetDevice(g));CK(cudaStreamSynchronize(dev[g].s));}
  mirrored=true;
 }
 void transfer(int from,F src,F dst,int floats){
  int to=1-from;
  CK(cudaSetDevice(from));auto a=dev[from].s,b=dev[to].s;
  if(slot>=boundary_slots)throw runtime_error("transfer overflow");
  F ptr=relay[from]+(slot++)*6*D;
  NP_GPU(send,from,a,pcie_transfer);
  CK(cudaMemcpyAsync(ptr,src,floats*4,cudaMemcpyDeviceToHost,a));
  NP_STOP(send);
  CK(cudaEventRecord(pulse[from],a));
  CK(cudaSetDevice(to));CK(cudaStreamWaitEvent(b,pulse[from],0));
  NP_GPU(receive,to,b,pcie_transfer);
  CK(cudaMemcpyAsync(dst,ptr,floats*4,cudaMemcpyHostToDevice,b));
  NP_STOP(receive);
  // Each edge has its own slot; both streams finish before the next target.
  CK(cudaSetDevice(from));
 }
 void concurrent_body(int* tok,int count){
  refresh(count);slot=0;
  for(int g=0;g<2;g++){
   auto &c=dev[g];CK(cudaSetDevice(g));c.n=count;c.start=next;
   CK(cudaMemcpyAsync(c.pos,&next,4,cudaMemcpyHostToDevice,c.s));
  }
  CK(cudaSetDevice(0));auto &a=dev[0];int current=0;
  CK(cudaMemcpyAsync(a.tokens,tok,count*4,cudaMemcpyHostToDevice,a.s));
  {NP_GPU(span,0,a.s,embed);embed<<<dim3(12,count),256,0,a.s>>>(root[0]("token_embd").p,a.tokens,a.streams,3);}
  for(int i=0;i<40;i++){
   bool split=remote(i);int g=split?1-i/20:i/20;
   auto &c=dev[g];auto &l=blocks[i];
   if(current!=g){transfer(current,dev[current].streams,c.streams,3*D*count);current=g;}
   CK(cudaSetDevice(g));
   // A short prompt can switch KV ownership when only its output budget
   // changes. Keep the full MQA graph distinct from both split graphs.
   int key=(l.st?1000:(split?3000:3200))+i*4+(count-1)*2+int(can_undo);
   if(!split||!l.w.count("hc_moe_read.weight")){
    c.run_context(key,[&](){c.layer(split?twin[i]:l,can_undo,i);});continue;
   }
   auto &b=dev[1-g];auto &r=twin[i];
   // Only the dense card dereferences the mapping. The expert graph
   // uses pinned host addresses and exactly one DMA per direction.
   // Layer-stable offsets survive graph replay and changes in KV ownership.
   int off=route_base+i*4*D;
   rms3072<true,true><<<dim3(count,2),256,0,c.s>>>(
    c.streams,r.f("ffn_pre_exp_norm"),wire[g]+off,r.f("hc_moe_read"),
    r.f("attn_norm"),c.p(0),r.f("hc_attn_read"));
   CK(cudaEventRecord(pulse[g],c.s));
   c.run_context(key,[&](){
    if(r.st)c.gdp(r,c.p(0),c.p(2),can_undo);else c.mqa(r,c.p(0),c.p(2));
    c.write(r,"attn",c.p(2));
    c.read(r,"ffn","ffn_norm",c.p(0));
    NP_GPU(span,c.id,c.s,shared_dense_ffn);
    c.mm(r("ffn_up_shexp"),c.p(0),c.p(11),true);
    c.mm(r("ffn_down_shexp"),c.p(11),c.p(12));
   });
   CK(cudaSetDevice(1-g));
   CK(cudaStreamWaitEvent(b.s,pulse[g],0));
   b.run(2000+i*4+(count-1)*2,[&](){
    size_t bytes=count*D*sizeof(float);
    CK(cudaMemcpyAsync(b.p(1),relay[g]+off,bytes,cudaMemcpyHostToDevice,b.s));
    b.experts(l,b.p(1));
    CK(cudaMemcpyAsync(relay[g]+off+2*D,b.p(10),bytes,cudaMemcpyDeviceToHost,b.s));
   });
   CK(cudaEventRecord(pulse[1-g],b.s));
   CK(cudaSetDevice(g));CK(cudaStreamWaitEvent(c.s,pulse[1-g],0));
   NP_GPU(span,c.id,c.s,norms_mix);
   combine_mix<<<count*12,256,0,c.s>>>(c.streams,wire[g]+off+2*D,c.p(12),
                                      (half*)r("hc_ffn_mix").p,r.f("hc_ffn_write"));
  }
  CK(cudaSetDevice(1));auto &c=dev[1];
  c.rms(c.streams,root[1].f("output_norm"),c.hid,D,nullptr,root[1].f("hc_head_read"));
 }
