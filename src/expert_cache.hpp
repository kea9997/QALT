#pragma once
namespace tc {
// Independent, non-destructive tiers. Slots touched by any position in
// this window are protected until the following router synchronization.
template<int Experts> struct ExpertTier {
    struct Entry {int id=-1;uint64_t used=0;};
    std::vector<Entry> slots;
    int loc[Experts],freq[Experts]{},visits=0;
    bool aging=false;
    ExpertTier(){std::fill_n(loc,Experts,-1);}
    size_t size()const{return slots.size();}
    bool empty()const{return slots.empty();}
    void begin(bool shortHistory=false){
        if(aging&&++visits%(shortHistory?8:32)==0)for(auto& f:freq)f/=2;
    }
    int touch(int id,uint64_t epoch){
        int i=loc[id];
        if(i>=0){
            slots[i].used=epoch;
            if(aging)freq[id]=std::min(255,freq[id]+1);
        }
        return i;
    }
    int put(int id,uint64_t epoch,TwinResult* result=nullptr,const ExpertTier* gpu=nullptr,
            const ExpertTier* host=nullptr,uint64_t sweep=0){
        int choice=-1;
        // A RAM hit can displace a GPU-only copy and cause a later SSD
        // miss. During a disk read, favour the previous sweep instead:
        // the incoming weight will already occupy both tiers.
        const int uniqueCredit=host&&host->loc[id]<0?1:4;
        auto score=[&](Entry x){
            int recent=host&&epoch-x.used<=sweep?2:0;
            return 4*freq[x.id]+recent+(host&&host->loc[x.id]<0?uniqueCredit:0);
        };
        int duplicate=-1,mostHits=0;
        for(int i=0;i<int(size());i++){
            auto x=slots[i];
            if(x.id<0){choice=i;duplicate=-1;break;}
            if(x.used==epoch)continue;
            // A frequent GPU resident already has a durable copy. Prefer
            // recycling its RAM mirror over the sole copy of another expert.
            // Never discard a current source or a just-admitted cold entry.
            if(gpu&&gpu->loc[x.id]>=0&&gpu->freq[x.id]>mostHits){
                duplicate=i;
                mostHits=gpu->freq[x.id];
            }
            if(choice<0){choice=i;continue;}
            auto y=slots[choice];
            int delta=aging?score(x)-score(y):0;
            if(delta?delta<0:x.used<y.used)choice=i;
        }
        if(duplicate>=0)choice=duplicate;
        require(choice>=0,"cache window exceeds tier capacity");
        auto& slot=slots[choice];
        if(slot.id>=0){loc[slot.id]=-1;if(result)result->evictions+=3;}
        slot={id,epoch};
        return loc[id]=choice;
    }
};
struct RamSlab {
    Byte *ptr=nullptr,*allocation=nullptr;
    bool pinned=false;
    RamSlab(size_t bytes,bool tryPin,bool optionalPin=false){
        if(tryPin){
            auto status=cudaMallocHost(&allocation,bytes+4095);
            if(status==cudaSuccess){
                ptr=(Byte*)((uintptr_t(allocation)+4095)&~uintptr_t(4095));
                pinned=true;
                return;
            }
            if(status!=cudaErrorMemoryAllocation)check(status);
            cudaGetLastError();
            if(optionalPin)return;
        }
        ptr=(Byte*)VirtualAlloc(nullptr,bytes,MEM_RESERVE|MEM_COMMIT,PAGE_READWRITE);
        require(ptr!=nullptr,"RAM cache commit failed");
    }
    ~RamSlab(){if(pinned)cudaFreeHost(allocation);else if(ptr)VirtualFree(ptr,0,MEM_RELEASE);}
};
}
