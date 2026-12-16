#pragma once
namespace tc {
// A Work row has a large stride. Stage each active input once, and combine
// adjacent output slots within that row into a single transfer.
template<class F> inline void outputRuns(const DualExperts::Batch& b,F copy){
    for(int row=0;row<b.rows;row++){
        unsigned mask=b.mask[row];
        for(int slot=0;mask;){
            if(!(mask&1)){mask>>=1;++slot;continue;}
            int start=slot;
            do{mask>>=1;++slot;}while(mask&1);
            copy(row,start,slot-start);
        }
    }
}
inline void DualExperts::send(Work* main,cudaStream_t s,Batch& b,bool mmq){
    for(int j=0;j<b.size();j++){
        const auto& it=b.jobs.items[j];
        for(int k=0;k<it.size;k++){
            int row=it.pos[k];
            require(row<B&&it.slot[k]<K,"dual: invalid work location");
            if(!b.mask[row]){
                // Compute order or the dedicated activation fence protects qx.
                const void* src=mmq?static_cast<const void*>(main[row].qx):main[row].x;
                size_t n=mmq?packed:vec;
                check(cudaMemcpyAsync(bridge+row*D,src,n,cudaMemcpyDeviceToHost,s));
                staged+=2*n;
                b.rows=std::max(b.rows,row+1);
            }
            b.mask[row]|=1u<<it.slot[k];
        }
    }
    sent.mark(s);
}
inline void DualExperts::upload(const Batch& b,int i,size_t size){
    int slot=b.ringSlot[i];
    auto copy=aux->copy.s;
    auto times=aux->times.get();
    if(slot>=0)aux->slotDone[slot].block(copy);
    if(times)times->mark(i,LinkTimes::Start,copy);
    check(cudaMemcpyAsync(b.dst[i],b.source[i],size,cudaMemcpyHostToDevice,copy));
    if(times)times->mark(i,LinkTimes::End,copy);
    aux->ready[i].mark(copy);
}
// Caller owns the one secondary scope, including optional audit readbacks.
inline void DualExperts::submit(const Batch& b,int gate,int down,bool mmq,size_t size,Group& scratch){
    auto stream=aux->stream.s;
    auto times=aux->times.get();
    auto remote=reinterpret_cast<Work*>(aux->workspace.ptr);
    sent.block(stream);
    for(int row=0;row<b.rows;row++)if(b.mask[row]){
        void* dst=mmq?static_cast<void*>(remote[row].qx):remote[row].x;
        check(cudaMemcpyAsync(dst,bridge+row*D,mmq?packed:vec,cudaMemcpyHostToDevice,stream));
    }
    // No resident work means the copy engine can start immediately.
    if(b.resident&&b.misses){
        aux->actCopied.mark(stream);
        aux->actCopied.block(aux->copy);
    }
    auto execute=[&](const Group& g,int count){
        if(mmq){
            fastExperts<true,true>(gate,g,count,remote,stream);
            fastExperts<false>(down,g,count,remote,stream);
        }else{
            dispatch<true>(gate,g,count,remote,stream);
            dispatch<false>(down,g,count,remote,stream);
        }
    };
    if(times&&b.misses)times->hot(0,stream);
    if(b.resident)execute(b.jobs,b.resident);
    if(times&&b.misses)times->hot(1,stream);
    int lanes=0;
    for(int i=0;i<b.misses;i++)
        if(b.ringSlot[i]<0||lanes++<slots)upload(b,i,size);
    for(int i=0;i<b.misses;i++){
        scratch.items[0]=b.jobs.items[b.resident+i];
        if(times)times->mark(i,LinkTimes::Wait,stream);
        aux->ready[i].block(stream);
        if(times)times->mark(i,LinkTimes::Ready,stream);
        execute(scratch,1);
        if(b.ringSlot[i]>=0)aux->slotDone[b.ringSlot[i]].mark(stream);
        if(b.nextUse[i])upload(b,b.nextUse[i],size);
    }
    outputRuns(b,[&](int row,int slot,int count){
        check(cudaMemcpyAsync(bridge+(B+row*K+slot)*D,remote[row].parts+slot*D,
                              count*vec,cudaMemcpyDeviceToHost,stream));
        vectors+=count;staged+=2*count*vec;
    });
    aux->done.mark(stream);
    batches++;experts+=b.size();bytes+=size*b.size();
}
inline void DualExperts::finish(Work* main,cudaStream_t s,const Batch& b){
    aux->done.block(s);
    outputRuns(b,[&](int row,int slot,int count){
        auto p=bridge+(B+row*K+slot)*D;
        auto part=main[row].parts+slot*D;
        if(policy==2)check(cudaMemcpyAsync(p+U*D,part,count*vec,cudaMemcpyDeviceToHost,s));
        else check(cudaMemcpyAsync(part,p,count*vec,cudaMemcpyHostToDevice,s));
    });
    if(policy==2){
        check(cudaStreamSynchronize(s));
        outputRuns(b,[&](int row,int slot,int count){
            auto p=bridge+(B+row*K+slot)*D;
            require(!std::memcmp(p,p+U*D,count*vec),"dual: expert output mismatch");
            audited+=count;
        });
    }
}
}
