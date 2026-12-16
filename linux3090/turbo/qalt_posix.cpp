#include "qalt_posix.hpp"
#include <cerrno>
#include <cuda_runtime_api.h>
#include <algorithm>
#include "turbo_plan.hpp"
#include <cstdio>
#include <sys/types.h>
namespace fs=std::filesystem;
struct Part {uint64_t base,n,off; int fd;};
struct Layer {uint64_t start,bytes,experts;Part p[3];};
static ssize_t readat(int fd, char*dst,size_t n,uint64_t off){
 size_t done=0;
 while(done<n){ssize_t k=pread(fd,dst+done,n-done,off+done);
 if(k<0&&errno==EINTR)continue;if(k<0)return -1;if(!k)break;done+=k;}
 return done;
}
struct Bounce {
 char* ptr=nullptr;
 Bounce(){void* p=nullptr;if(!posix_memalign(&p,4096,17u<<20))ptr=(char*)p;}
 ~Bounce(){free(ptr);}
};
static ssize_t expert_read(int fd,char* dst,size_t n,uint64_t pos){
 thread_local Bounce buf;
 if(!buf.ptr||n>(16u<<20)) return -1;
 size_t pad=pos%4096;size_t amount=(n+pad+4095)&~size_t(4095);
 ssize_t got;
 do {got=pread(fd,buf.ptr,amount,pos-pad);} while(got<0&&errno==EINTR);
 if(got<ssize_t(pad+n))return -1;
 memcpy(dst,buf.ptr+pad,n);
 return n;
}
struct QFile {
 char* secondary=nullptr;
 size_t extent=0,capacity=0;
 std::unordered_map<uint64_t,std::pair<size_t,size_t>> cache;
 std::atomic<uint64_t> served{0},disk_bytes{0};
 bool direct=getenv("QALT_DIRECT")!=nullptr;
 int fd=-1;uint64_t bytes=0;
 std::unordered_map<std::string,int> files;
 std::vector<Layer> layers;
 std::atomic<bool> done{false};ssize_t got=-1;
 ~QFile(){
 if(secondary){int old=0;cudaGetDevice(&old);cudaSetDevice(1);cudaFree(secondary);cudaSetDevice(old);
 fprintf(stderr,"second_gpu_served_bytes=%lu\n",served.load());}
 if(fd>=0)close(fd);for(auto& kv:files)if(kv.second>=0)close(kv.second);}
 bool openMap(const fs::path& path){
  const char* dir=getenv("QALT_GGUF_DIR");if(!dir)return false;
  std::ifstream f(path);
  for(int i=0;i<40;i++){
   Layer l{};l.start=bytes;
   if(!(f>>l.bytes>>l.experts)||!l.bytes||l.bytes>(16u<<20)||l.experts!=384)return false;
   bytes+=l.bytes*l.experts;
   for(auto& p:l.p){
    std::string name;
    if(!(f>>p.base>>p.n>>p.off>>name)||fs::path(name).filename()!=name||p.base>l.bytes||!p.n||p.n>l.bytes-p.base)return false;
    if(!files.count(name))files[name]=open((fs::path(dir)/name).c_str(),O_RDONLY|O_CLOEXEC|(direct?O_DIRECT:0));
    p.fd=files[name];struct stat st{};
    if(p.fd<0||fstat(p.fd,&st)||p.off>uint64_t(st.st_size)||l.experts*p.n>st.st_size-p.off)return false;
    if(!direct)posix_fadvise(p.fd,0,0,POSIX_FADV_NORMAL);
   }
   layers.push_back(l);
  }
  return true;
 }
 ssize_t get(char* dst,size_t n,uint64_t off){
  if(fd>=0)return readat(fd,dst,n,off);
  if(secondary){
   auto i=cache.find(off);
   if(i!=cache.end()&&i->second.second==n){
    if(cudaSetDevice(1)!=cudaSuccess||cudaMemcpy(dst,secondary+i->second.first,n,cudaMemcpyDeviceToHost)!=cudaSuccess)return -1;
    served.fetch_add(n);return n;
   }
  }
  disk_bytes.fetch_add(n,std::memory_order_relaxed);return disk(dst,n,off);
 }
 ssize_t disk(char* dst,size_t n,uint64_t off){
  for(const auto& l:layers)if(off>=l.start&&off<l.start+l.bytes*l.experts){
   if(n!=l.bytes||(off-l.start)%l.bytes)return -1;
   uint64_t e=(off-l.start)/l.bytes;
   size_t at=0;
   for(auto p:l.p){
    if(p.base<at)return -1;
    memset(dst+at,0,p.base-at);
    if((direct?expert_read:readat)(p.fd,dst+p.base,p.n,p.off+e*p.n)!=ssize_t(p.n))return -1;
    at=p.base+p.n;
   }
   memset(dst+at,0,n-at);return n;
  }
  return -1;
 }
};
struct IOQueue{
 std::mutex m;std::condition_variable ready,finished;
 std::deque<std::function<void()>> work;
 std::vector<std::thread> threads;bool stop=false;
 IOQueue(){for(int i=0;i<12;i++)threads.emplace_back([this]{
  for(;;){
   std::unique_lock lock(m);ready.wait(lock,[&]{return !work.empty()||stop;});
   if(work.empty())return;
   auto fn=std::move(work.front());work.pop_front();lock.unlock();fn();
  }
 });}
 ~IOQueue(){{std::lock_guard lock(m);stop=true;}ready.notify_all();for(auto& t:threads)t.join();}
};
static IOQueue& pool(){static IOQueue q;return q;}
HANDLE CreateFileW(const wchar_t*name,int mode,int,void*,int,int,void*){
 auto f=std::make_unique<QFile>();fs::path p(name);
 if(p.filename()=="map.txt"){if(!f->openMap(p))return nullptr;}
 else{
 f->fd=open(p.c_str(),(mode==GENERIC_WRITE?(O_CREAT|O_EXCL|O_WRONLY):O_RDONLY)|O_CLOEXEC,0600);
 struct stat s{};if(f->fd<0||fstat(f->fd,&s))return nullptr;
 f->bytes=s.st_size;posix_fadvise(f->fd,0,0,POSIX_FADV_RANDOM);
 }
 return f.release();
}
bool GetFileSizeEx(HANDLE f,LARGE_INTEGER*x){x->QuadPart=f->bytes;return true;}
HANDLE CreateEventW(void*,int,int,void*){return new QFile();}
void CloseHandle(HANDLE f){delete f;}
void ResetEvent(HANDLE e){e->done=false;}
bool ReadFile(HANDLE f,void*d,DWORD n,void*,OVERLAPPED*r){
 auto& q=pool();auto e=r->hEvent;uint64_t pos=r->Offset+(uint64_t(r->OffsetHigh)<<32);
 {std::lock_guard lock(q.m);q.work.emplace_back([=,&q]{
   auto k=f->get(static_cast<char*>(d),n,pos);
   {std::lock_guard guard(q.m);e->got=k;e->done=true;}q.finished.notify_all();
 });}q.ready.notify_one();return true;
}
bool WriteFile(HANDLE f,const void*d,DWORD n,DWORD*k,void*){auto v=write(f->fd,d,n);*k=v<0?0:v;return v==n;}
bool HasOverlappedIoCompleted(OVERLAPPED*r){return r->hEvent->done.load();}
bool GetOverlappedResult(HANDLE,OVERLAPPED*r,DWORD*n,int){
 auto& q=pool();std::unique_lock lock(q.m);q.finished.wait(lock,[&]{return r->hEvent->done.load();});
 auto k=r->hEvent->got;if(k<0)return false;*n=k;return true;
}
int GetLastError(){return errno;}
DWORD WaitForMultipleObjects(int n,HANDLE*es,int,int){
 auto& q=pool();std::unique_lock lock(q.m);for(;;){for(int i=0;i<n;i++)if(es[i]->done)return i;q.finished.wait(lock);}
}

size_t qalt_secondary_allocate(HANDLE f){
 constexpr size_t MiB=1ull<<20;
 const size_t reserve=tc::turboOption("QALT_SECOND_RESERVE_MIB",1024,1048576)+12*(std::max(12u,tc::turboOption("QALT_SECOND_RING",12,48))-12);
 if(cudaSetDevice(1)!=cudaSuccess)throw std::runtime_error("GPU1 unavailable");
 struct Restore {~Restore(){cudaSetDevice(0);}} restore;
 size_t free=0,total=0;
 if(cudaMemGetInfo(&free,&total)!=cudaSuccess||free/MiB<=reserve)
    throw std::runtime_error("GPU1 headroom unavailable");
 size_t safe=free/MiB-reserve;
 size_t want=std::min<size_t>(safe,tc::turboOption("QALT_SECOND_MIB",safe,1048576));
 if(!want||cudaMalloc((void**)&f->secondary,want*MiB)!=cudaSuccess)
    throw std::runtime_error("GPU1 resident allocation failed");
 fprintf(stderr,"secondary_pool_mib=%zu secondary_free_vram_mib=%zu secondary_reserve_mib=%zu\n",
         want,free/MiB,reserve);
 return f->capacity=want*MiB;
}

void qalt_secondary(HANDLE f,std::vector<SecondaryLoad>& loads){
 if(!f||!f->secondary||loads.empty()||f->extent)
    throw std::runtime_error("invalid secondary placement");
 size_t length=0;
 for(auto& job:loads){
   if(job.bytes>f->capacity-length)throw std::runtime_error("secondary capacity exceeded");
   job.device=reinterpret_cast<unsigned char*>(f->secondary+length);
   length+=job.bytes;
 }
 std::atomic<size_t> next{0};std::atomic<bool> failed{false};
 std::vector<std::thread> workers;
 for(int j=0;j<10;j++)workers.emplace_back([&](){
  if(cudaSetDevice(1)!=cudaSuccess){failed=true;return;}
  std::vector<char> tmp(16u<<20);
  while(!failed){
   size_t i=next.fetch_add(1);if(i>=loads.size())break;
   auto& job=loads[i];
   const void* source=job.backing;
   if(!source){
     if(f->disk(tmp.data(),job.bytes,job.position)!=ssize_t(job.bytes)){failed=true;break;}
     source=tmp.data();
   }
   if(cudaMemcpy(job.device,source,job.bytes,cudaMemcpyHostToDevice)!=cudaSuccess){
       failed=true;break;
   }
  }
 });
 for(auto& t:workers)t.join();
 if(failed)throw std::runtime_error("Failed to stage QALT secondary GPU cache");
 // QFile readers may run on other threads. Publish fixed slots exactly
 // once. A backed slot can change identity on any subsequent decode.
 for(auto& job:loads)if(!job.backing){
   size_t offset=reinterpret_cast<char*>(job.device)-f->secondary;
   f->cache.emplace(job.position,std::make_pair(offset,job.bytes));
 }
 f->extent=length;
 fprintf(stderr,"secondary_unique_experts=%zu secondary_fixed=%zu bytes=%zu\n",loads.size(),f->cache.size(),length);
}

// Immutable after warmup. Only device 1 dereferences the returned pointer.
const unsigned char* qalt_secondary_lookup(HANDLE f,uint64_t offset,uint64_t length){
 if(!f||!f->secondary)return nullptr;
 auto hit=f->cache.find(offset);
 if(hit==f->cache.end()||hit->second.second!=length)return nullptr;
 return reinterpret_cast<const unsigned char*>(f->secondary+hit->second.first);
}
uint64_t qalt_disk_bytes(HANDLE f){return f->disk_bytes.load(std::memory_order_relaxed);}
