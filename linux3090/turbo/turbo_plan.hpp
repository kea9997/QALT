#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace tc {
inline unsigned turboOption(const char* name,unsigned fallback,unsigned limit){
    const char* raw=std::getenv(name);
    if(!raw||std::string(raw)=="auto")return fallback;
    std::string value(raw);
    if(value.empty()||value.find_first_not_of("0123456789")!=std::string::npos||
       std::stoul(value)>limit)throw std::invalid_argument(name);
    return unsigned(std::stoul(value));
}

// The measured 720 MiB nominal allowance left 551 MiB after prewarm.
// Keep the final 704/1536 MiB check independent of this sizing allowance.
constexpr unsigned cacheGuardMiB(bool roomy){return roomy?976:1808;}

struct TurboFeatures {
    enum : unsigned {RouteGraph=1,FusedFFN=2,EarlySend=4,SplitHead=8,FixedMMQ=16,
                     SortAnchors=32,SharedGraph=64,GraphD2H=128,PackedDraft=256,All=511};
    unsigned defaults=0,active=0;
    bool sharedOverride=false;
    bool has(unsigned bit)const{return (active&bit)!=0;}
    unsigned resolve(unsigned mask,unsigned values)const{
        if((mask&~All)||(values&~mask))throw std::invalid_argument("invalid Turbo feature mask");
        unsigned bits=(defaults&~mask)|values;
        if(!(mask&SharedGraph)&&!sharedOverride){
            if(bits&RouteGraph)bits|=SharedGraph;else bits&=~SharedGraph;
        }
        if(!(bits&RouteGraph))bits&=~GraphD2H;
        return bits;
    }
    void configure(){
        const char* shared=std::getenv("QALT_SHARED_GRAPH");
        sharedOverride=shared&&std::string(shared)!="auto";
        defaults=0;
        static constexpr const char* names[]={"QALT_ROUTE_GRAPH","QALT_FUSED_FFN","QALT_EARLY_SEND",
            "QALT_SPLIT_HEAD","QALT_FIXED_MMQ","QALT_SORT_ANCHORS","QALT_SHARED_GRAPH","QALT_GRAPH_D2H","QALT_PACKED_DRAFT"};
        for(unsigned i=0;i<sizeof(names)/sizeof(*names);++i)if(turboOption(names[i],(1u<<i)==GraphD2H,1))defaults|=1u<<i;
        active=resolve(0,0);
    }
};

// Round-robin full ranks, then pack the cheapest remaining layers first.
// Allocate all sole RAM copies before spending anything on adaptive slots.
template<int Layers,int Experts> struct TurboPlan {
    struct Row {size_t bytes;int primary,peer=0,host=0,backing=0,peerBacking=0;};
    Row rows[Layers]{};
    size_t secondaryBytes=0,hostBytes=0;
    // Prewarm assigns host slots in manifest order. Skip sole GPU copies
    // and stop at the first unaffordable RAM row, even across layers.
    std::array<size_t,Layers> pinnedPrefix(const uint16_t* order,size_t budget)const{
        std::array<size_t,Layers> quotas{};
        int ordinal[Layers]{};
        for(int i=0;i<Layers*Experts;i++){
            int l=order[i]/Experts,k=ordinal[l]++;
            auto& r=rows[l];
            if(k<r.primary-r.backing ||
               (k>=r.primary&&k<r.primary+r.peer-r.peerBacking))continue;
            if(r.bytes>budget)break;
            ++quotas[l];budget-=r.bytes;
        }
        return quotas;
    }
    void plan(size_t deviceBudget,size_t ramBudget,int primaryBacking=16,int peerBacking=11){
        std::array<int,Layers> index{};
        for(int l=0;l<Layers;l++)index[l]=l;
        std::stable_sort(index.begin(),index.end(),[&](int a,int b){return rows[a].bytes<rows[b].bytes;});
        for(int rank=0;rank<Experts;rank++){
            bool added=false;
            for(int l:index){
                auto& r=rows[l];
                if(r.primary+r.peer>=Experts||secondaryBytes+r.bytes>deviceBudget)continue;
                secondaryBytes+=r.bytes;++r.peer;added=true;
            }
            if(!added)break;
        }
        for(auto& r:rows){
            r.host=Experts-r.primary-r.peer;
            hostBytes+=r.host*r.bytes;
        }
        if(hostBytes>ramBudget)throw std::runtime_error("TC_RAM_MIB insufficient for full expert coverage");
        // Spend the remaining bytes in complete ranks where possible. Under
        // pressure drop peer ranks first, then shrink primary across layers.
        auto back=[&](int depth,bool peer){
            for(int rank=0;rank<depth;rank++)for(int l:index){
                auto& r=rows[l];
                if(rank>=(peer?r.peer:r.primary)||hostBytes+r.bytes>ramBudget)continue;
                ++r.host;
                ++(peer?r.peerBacking:r.backing);
                hostBytes+=r.bytes;
            }
        };
        back(primaryBacking,false);
        back(peerBacking,true);
    }
};

enum class MissRoute {Dual,Primary,Secondary};
struct MissPlan {
    int primary,primaryAnchors;
    // Input order is anchors followed by drafts. Move only the necessary
    // drafts ahead of peer anchors, preserving order within both links.
    template<class T> void partition(T* ids,int anchors)const{
        if(primaryAnchors<anchors&&primary>primaryAnchors)
            std::rotate(ids+primaryAnchors,ids+anchors,ids+anchors+(primary-primaryAnchors));
    }
};
inline MissPlan planMisses(MissRoute route,int misses,int anchors,int writable0,int writable1,
                           int hot0,int hot1){
    if(!misses||route==MissRoute::Primary)return {misses,anchors};
    if(route==MissRoute::Secondary)return {0,0};
    // Microsecond estimates, pending live calibration. Resident execution
    // overlaps DMA, with a small per-expert cost for concurrent work.
    constexpr int dma=640,hot=12,setup=50,returns=10,unadmitted=110;
    MissPlan best{};
    int cost=INT32_MAX;
    int minimum=misses>1?1:0;
    for(int m0=minimum;m0<=misses-minimum;++m0){
        int m1=misses-m0;
        int a0=std::min({anchors,writable0,m0});
        int a1=std::min({anchors-a0,writable1,m1});
        int t0=hot0*hot+m0*dma;
        int t1=hot1*hot+m1*dma+(m1||hot1?returns:0)+(m1&&!hot1?setup:0);
        int score=std::max(t0,t1)+unadmitted*(anchors-a0-a1);
        if(score<=cost){
            cost=score;
            best={m0,std::min(m0,anchors-a1)};
        }
    }
    return best;
}
}
