// CPU-only cache regression. Build with MSVC and the CUDA headers.
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

using Byte=unsigned char;
struct TwinResult {int evictions=0;};
static void require(bool ok,const char* message){if(!ok)throw std::runtime_error(message);}
static void check(cudaError_t result){require(result==cudaSuccess,"CUDA error");}
#include "../src/expert_cache.hpp"

using Tier=tc::ExpertTier<384>;
static void validate(const Tier& t){
    for(int id=0;id<384;++id){
        int i=t.loc[id];
        if(i>=0)assert(size_t(i)<t.size()&&t.slots[i].id==id);
    }
    for(int i=0;i<int(t.size());++i){
        int id=t.slots[i].id;
        if(id>=0)assert(t.loc[id]==i);
    }
}
int main(){
    {
        Tier device,ram;
        device.aging=ram.aging=true;
        device.slots.resize(3);
        ram.slots.resize(2);
        for(int id=0;id<3;id++)device.put(id,1);
        ram.put(1,1);
        ram.put(2,1);
        device.touch(1,2);
        // Entry 0 only exists on device. The active RAM mirror 1 is
        // protected during this window. Entry 2 can be fetched again.
        assert(device.put(3,2,nullptr,nullptr,&ram)==2);
        assert(device.loc[0]==0&&device.loc[1]==1);
        device.freq[0]=ram.freq[1]=8;
        for(int i=0;i<8;++i){device.begin(true);ram.begin();}
        assert(device.freq[0]==4&&ram.freq[1]==8);
        validate(device);
        validate(ram);
    }
    // Equal frequencies. A RAM hit protects the sole GPU copy, while a
    // disk miss favours the mirror that was just used one sweep ago.
    for(bool disk:{false,true}){
        Tier gpu,host;
        gpu.aging=true;
        gpu.slots.resize(2);host.slots.resize(2);
        gpu.put(0,1);gpu.put(1,41);host.put(1,1);
        if(!disk)host.put(2,1);
        assert(gpu.put(2,81,nullptr,nullptr,&host,40)==(disk?0:1));
        validate(gpu);
    }
    Tier gpu,host;
    gpu.aging=host.aging=true;
    gpu.slots.resize(48);
    host.slots.resize(72);
    for(int id=0;id<72;id++)host.put(id,1);
    for(int id:{8,13}){
        gpu.put(id,1);
        gpu.touch(id,2);
    }
    gpu.touch(13,2);
    host.touch(13,2);
    Tier legacy=host;
    assert(legacy.put(99,2)==0);
    assert(host.put(99,2,nullptr,&gpu)==8);
    assert(host.loc[13]==13&&host.loc[0]==0);
    host.slots.resize(96);
    assert(host.put(100,3,nullptr,&gpu)==72);
    std::mt19937 random(32);
    for(uint64_t epoch=4;epoch<20004;epoch++){
        gpu.begin(true);
        host.begin();
        int used[48];
        for(int& id:used){
            id=int(random()%384);
            if(gpu.touch(id,epoch)<0)gpu.put(id,epoch,nullptr,nullptr,&host);
            if(host.touch(id,epoch)<0)host.put(id,epoch,nullptr,&gpu);
        }
        for(int id:used)assert(host.loc[id]>=0&&gpu.loc[id]>=0);
        validate(gpu);
        validate(host);
    }
    std::puts("PASS cache growth, LFU fallback, DMA source protection and 20000 windows");
}
