#pragma once
// Included in the Linux dual build only. Device 0 owns routing and reduction.
// Device 1 never dereferences primary-device pointers. Cross-device events
// order two pinned host mailboxes without requiring CUDA peer access.
namespace tc {
struct SecondaryScope {
    SecondaryScope(){check(cudaSetDevice(1));}
    ~SecondaryScope(){cudaSetDevice(0);}
};
struct DualExperts {
    static constexpr size_t vec=D*sizeof(float);
    struct Device {
        Stream stream;
        Event done;
        Arena workspace{sizeof(Work)*B};
    };
    Event sent;
    std::unique_ptr<Device> aux;
    float *bridge=nullptr;
    const Byte* weights[L][N]{};
    int policy=1; // 0 cache only, 1 remote execution, 2 duplicate and audit
    uint64_t batches=0,experts=0,vectors=0,bytes=0,staged=0,audited=0;
    DualExperts(){
        SecondaryScope scope;
        aux=std::make_unique<Device>();
        check(cudaHostAlloc(&bridge,(B+2*U)*vec,cudaHostAllocPortable));
    }
    DualExperts(const DualExperts&)=delete;
    ~DualExperts(){
        if(aux){
            int old=0;cudaGetDevice(&old);
            cudaSetDevice(1);cudaStreamSynchronize(aux->stream);
            aux.reset();cudaSetDevice(old);
        }
        if(bridge)cudaFreeHost(bridge);
        std::fprintf(stderr,"dual_batches=%lu experts=%lu vectors=%lu weight_bytes=%lu bridge_bytes=%lu audited=%lu\n",
            batches,experts,vectors,bytes,staged,audited);
    }
    void submit(Work* main,cudaStream_t s,const Group& group,int n,int gate,int down,bool mmq,size_t size);
    void finish(Work* main,cudaStream_t s,const Group& group,int n);
};
}
