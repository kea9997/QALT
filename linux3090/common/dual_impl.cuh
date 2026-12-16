#pragma once
namespace tc {
inline void DualExperts::submit(Work* main,cudaStream_t s,const Group& group,int n,
                                int gate,int down,bool mmq,size_t size){
    bool active[B]{}; int rows=0;
    for(int j=0;j<n;j++){
        auto& item=group.items[j];
        for(int k=0;k<item.size;k++){
            int row=item.pos[k];
            require(row<B && item.slot[k]<K,"dual: invalid work location");
            if(!active[row]){
                active[row]=true;
                rows=std::max(rows,row+1);
                check(cudaMemcpyAsync(bridge+row*D,main[row].x,vec,cudaMemcpyDeviceToHost,s));
                staged+=2*vec;
            }
        }
    }
    sent.mark(s);
    SecondaryScope scope;
    auto stream=aux->stream.s;
    auto remote=reinterpret_cast<Work*>(aux->workspace.ptr);
    sent.block(stream);
    for(int row=0;row<rows;row++)if(active[row])
        check(cudaMemcpyAsync(remote[row].x,bridge+row*D,vec,cudaMemcpyHostToDevice,stream));
    if(mmq){
        // fastExperts normally reuses qx left by the shared FFN on GPU 0.
        quantWork<<<dim3(D/256,rows),256,0,stream>>>(remote);
        check(cudaGetLastError());
        fastExperts<true>(gate,group,n,remote,stream);
        fastExperts<false>(down,group,n,remote,stream);
    }else{
        dispatch<true>(gate,group,n,remote,stream);
        dispatch<false>(down,group,n,remote,stream);
    }
    for(int j=0;j<n;j++){
        auto& it=group.items[j];
        for(int k=0;k<it.size;k++){
            int row=it.pos[k],slot=it.slot[k];
            check(cudaMemcpyAsync(bridge+(B+row*K+slot)*D,remote[row].parts+slot*D,
                                  vec,cudaMemcpyDeviceToHost,stream));
            vectors++;staged+=2*vec;
        }
    }
    aux->done.mark(stream);
    batches++;experts+=n;bytes+=size*n;
}
inline void DualExperts::finish(Work* main,cudaStream_t s,const Group& group,int n){
    // The next layer's selected.await() is also the reuse fence for bridge.
    aux->done.block(s);
    for(int j=0;j<n;j++){
        auto& it=group.items[j];
        for(int k=0;k<it.size;k++){
            int row=it.pos[k],slot=it.slot[k],offset=(B+row*K+slot)*D;
            auto part=main[row].parts+slot*D;
            if(policy==2)check(cudaMemcpyAsync(bridge+offset+U*D,part,vec,cudaMemcpyDeviceToHost,s));
            else check(cudaMemcpyAsync(part,bridge+offset,vec,cudaMemcpyHostToDevice,s));
        }
    }
    if(policy==2){
        check(cudaStreamSynchronize(s));
        for(int j=0;j<n;j++){
            auto& it=group.items[j];
            for(int k=0;k<it.size;k++){
                auto p=bridge+(B+it.pos[k]*K+it.slot[k])*D;
                require(!std::memcmp(p,p+U*D,vec),"dual: expert output mismatch");
                audited++;
            }
        }
    }
}
}
