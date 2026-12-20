// Mutate only when the request lock is held. Only move quantized MoE
// tensors. Their bytes, quantization, expert order and layout are unchanged.
struct Loan { W *weight; size_t bytes; B *host; };
vector<Loan> loans;
void invalidate_graphs(){
 for (int i=0;i<2;++i){
  CK(cudaSetDevice(i)); CK(cudaDeviceSynchronize());
  auto &gs=dev[i].graphs;
  while(!gs.empty()){
   auto it=gs.begin();
   CK(cudaGraphExecDestroy(it->second));gs.erase(it);
  }
 }
}
size_t peer_free(){
 CK(cudaSetDevice(1));size_t available,total;
 CK(cudaMemGetInfo(&available,&total));
 return available>>20;
}
void apply_loan(int target){
 if(target<0||target>18000)throw runtime_error("Invalid reservation");
 invalidate_graphs();
 if(!target){
  while(!loans.empty()){
   auto &loan=loans.back();
   B *p=mem<B>(loan.bytes);
   try{
    CK(cudaMemcpy(p,loan.host,loan.bytes,cudaMemcpyHostToDevice));
    CK(cudaFreeHost(loan.host));
   }
   catch(...){cudaFree(p);throw;}
   loan.weight->p=p;
   loans.pop_back();
  }
 }else{
  // Reserve before freeing any weights. Publishing a completed move
  // must never allocate or throw after its previous storage is gone.
  size_t slots=0;
  for(int i=20;i<40+int(mtp);++i)slots+=blocks[i].w.size();
  loans.reserve(slots);
  for(int i=20;i<40+int(mtp)&&peer_free()<size_t(target)+128;++i){
   for(auto &entry:blocks[i].w){
    const auto& name=entry.first;
    W *w=&entry.second;
    if(name.find("_exps.")==string::npos||peer_free()>=size_t(target)+128)continue;
    bool moved=false;
    for(auto &l:loans)if(l.weight==w)moved=true;
    if(moved)continue;
    auto bytes=sizes[i].at(name);
    B *host,*mapped;
    CK(cudaHostAlloc(&host,bytes,cudaHostAllocMapped|cudaHostAllocPortable));
    try{
     CK(cudaHostGetDevicePointer(&mapped,host,0));
     CK(cudaMemcpy(host,w->p,bytes,cudaMemcpyDeviceToHost));
     CK(cudaFree(w->p));
    }catch(...){cudaFreeHost(host);throw;}
    loans.push_back({w,bytes,host});
    w->p=mapped;
   }
  }
 }
}
// Report committed moves even if a later tensor failed to move. Preserve
// the original error if the device cannot report its free memory either.
void change_loan(int target,size_t *available,size_t *lent){
 auto report=[&](){
  *lent=0;
  for(const auto &l:loans)*lent+=l.bytes;
  *available=0;
  *available=peer_free();
 };
 try{apply_loan(target);}
 catch(...){
  cudaGetLastError();
  try{report();}catch(...){}
  throw;
 }
 report();
 if(*available<size_t(target))throw runtime_error("Cannot reserve enough GPU memory");
}
