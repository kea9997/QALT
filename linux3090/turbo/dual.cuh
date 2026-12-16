#pragma once
namespace tc {
struct SecondaryScope {
    SecondaryScope(){check(cudaSetDevice(1));}
    ~SecondaryScope(){cudaSetDevice(0);}
};

// One reusable layer of timestamps per GPU. The normal next router fence (or
// end-of-verification barrier) guarantees completion before collection.
struct LinkTimes {
    enum Mark {Start,End,Wait,Ready};
    cudaEvent_t resident[2]{},stamp[U][4]{};
    int used=0;
    uint64_t dmaNs=0,waitNs=0,overlapNs=0;
    LinkTimes(){
        for(auto& e:resident)check(cudaEventCreate(&e));
        for(auto& row:stamp)for(auto& e:row)check(cudaEventCreate(&e));
    }
    ~LinkTimes(){
        for(auto e:resident)cudaEventDestroy(e);
        for(auto& row:stamp)for(auto e:row)cudaEventDestroy(e);
    }
    void mark(int i,Mark m,cudaStream_t s){
        check(cudaEventRecord(stamp[i][m],s));
        if(m==Ready)used=i+1;
    }
    void hot(int i,cudaStream_t s){check(cudaEventRecord(resident[i],s));}
    void collect(){
        if(!used)return;
        auto ns=[](cudaEvent_t a,cudaEvent_t b){
            float ms=0;check(cudaEventElapsedTime(&ms,a,b));return int64_t(ms*1e6);
        };
        auto span=ns(resident[0],resident[1]);
        for(int i=0;i<used;i++){
            auto& t=stamp[i];
            auto offset=ns(resident[0],t[Start]),duration=ns(t[Start],t[End]);
            dmaNs+=duration;waitNs+=ns(t[Wait],t[Ready]);
            overlapNs+=std::max<int64_t>(0,std::min(span,offset+duration)-std::max<int64_t>(0,offset));
        }
        used=0;
    }
};
struct DualExperts {
    static constexpr size_t vec=D*sizeof(float),stride=12*MiB;
    static constexpr size_t packed=sizeof(Work::qx);
    static_assert(packed==5760&&packed<=vec);
    struct Device {
        Stream stream,copy;
        Event done,headDone,actCopied,ready[U],slotDone[U],readback[U];
        Arena workspace{sizeof(Work)*B};
        Arena ring;
        std::unique_ptr<LinkTimes> times;
        explicit Device(int slots):ring(slots*stride){
            check(cudaMemsetAsync(workspace.ptr,0,sizeof(Work)*B,stream));
        }
    };
    struct Batch {
        Group jobs{};
        int resident=0,misses=0,rows=0;
        unsigned mask[B]{};
        Byte* dst[U]{};
        int ringSlot[U]{},nextUse[U]{},last[U]{},temporary=0;
        void reserve(int i,Byte* target,Device& device,int slots){
            int slot=ringSlot[i]=target?-1:temporary++%slots;
            if(slot>=0){
                if(last[slot])nextUse[last[slot]-1]=i;
                last[slot]=i+1;
                target=device.ring.ptr+slot*stride;
            }
            dst[i]=target;
        }
        const Byte* source[U]{};
        int size()const{return resident+misses;}
    };
    Event sent,headSent,ready[U],slotDone[U];
    std::unique_ptr<Device> aux;
    std::unique_ptr<LinkTimes> times;
    float *bridge=nullptr;
    const Byte* weights[L][N]{};
    int policy=1,slots=12;
    MissRoute route=MissRoute::Dual;
    uint64_t readbackBytes=0,admissions[2]{},adaptive[2]{};
    uint64_t batches=0,experts=0,vectors=0,bytes=0,staged=0,audited=0;
    uint64_t pinned=0,pageable=0,miss[2]{},hist[4]{},hits[2]{},pinnedH2D=0,pageableH2D=0;
    DualExperts(){
        slots=turboOption("QALT_SECOND_RING",12,U);
        require(slots>=1,"QALT_SECOND_RING must be positive");
        std::string mode=getenv("QALT_MISS_ROUTE")?getenv("QALT_MISS_ROUTE"):"dual";
        if(mode=="gpu0")route=MissRoute::Primary;
        else if(mode=="gpu1")route=MissRoute::Secondary;
        else require(mode=="dual","invalid QALT_MISS_ROUTE");
        if(turboOption("QALT_PROF_EVENTS",0,1))times=std::make_unique<LinkTimes>();
        SecondaryScope scope;
        aux=std::make_unique<Device>(slots);
        if(times)aux->times=std::make_unique<LinkTimes>();
        check(cudaHostAlloc(&bridge,(B+2*U)*vec,cudaHostAllocPortable));
    }
    DualExperts(const DualExperts&)=delete;
    ~DualExperts(){
        if(aux){
            int old=0;cudaGetDevice(&old);
            cudaSetDevice(1);cudaStreamSynchronize(aux->copy);cudaStreamSynchronize(aux->stream);
            aux.reset();cudaSetDevice(old);
        }
        if(bridge)cudaFreeHost(bridge);
        std::fprintf(stderr,"gpu0_admissions=%lu gpu1_admissions=%lu\n",admissions[0],admissions[1]);
        std::fprintf(stderr,"dual_batches=%lu experts=%lu vectors=%lu weight_bytes=%lu bridge_bytes=%lu audited=%lu pinned_h2d_count=%lu pageable_h2d_count=%lu\n",
            batches,experts,vectors,bytes,staged,audited,pinnedH2D,pageableH2D);
    }
    void collect(){
        if(times){
            times->collect();
            if(aux->times->used){SecondaryScope scope;aux->times->collect();}
        }
    }
    void send(Work* main,cudaStream_t s,Batch& b,bool mmq);
    void upload(const Batch& b,int i,size_t size);
    void submit(const Batch& b,int gate,int down,bool mmq,size_t size,Group& scratch);
    void finish(Work* main,cudaStream_t s,const Batch& b);
};
}
