// Native TensorFold block-readout DFlash2 support for NemoChonk Nano.
using bf=__nv_bfloat16;
using bp=bf*;
__device__ inline float F32(bf v){return __bfloat162float(v);}
__device__ inline bf bf16(float v){return __float2bfloat16_rn(v);}
__global__ void collect_readout(F x,bp dest,int stride,int slot){
 int i=blockIdx.x*256+threadIdx.x,t=blockIdx.y;
 dest[(t*stride+slot)*D+i]=bf16(x[t*D+i]);
}
__global__ void gather_taps(bp a,bp dst){
 int i=blockIdx.x*256+threadIdx.x;
 dst[blockIdx.y*5*D+i]=a[blockIdx.y*2*D+i];
}
__global__ void rmsbf(bp x,bp weight,bp out){
 int i=threadIdx.x;
 x+=blockIdx.x*D;out+=blockIdx.x*D;
 float ss=0;
 for(int j=i;j<D;j+=256){float a=F32(x[j]);ss+=a*a;}
 float inv=rsqrtf(reduce(ss)/D+1e-6f);
 for(int j=i;j<D;j+=256)out[j]=bf16(F32(bf16(F32(x[j])*inv))*F32(weight[j]));
}
__global__ void fill_input(F token,bp mask,bp residual){
 int i=blockIdx.x*256+threadIdx.x;
 residual[i]=i<D?bf16(token[i]):mask[i%D];
}
// DFlash2 dynamic convolutions. 16 adjacent channels share dynamic filters.
__global__ void conv4(bp x,bp base,bp dyn,bp out,int side){
 int row=blockIdx.y,c=blockIdx.x*256+threadIdx.x;
 float v=0;
 #pragma unroll
 for(int i=0;i<4;i++)if(i<=row){
  float u=F32(x[(row-i)*D+c]);
  float b=F32(base[(4*side+i)*D+c]),d=F32(dyn[row*1536+(side*4+i)*192+c/16]);
  v=F32(bf16(v+F32(bf16(b*u))));
  v=F32(bf16(fmaf(d,u,v)));
 }
 int k=row*D+c;
 out[k]=bf16(v+(side?F32(out[k]):0.f));
}
__global__ void swiglu(bp a,bp b){
 int i=blockIdx.x*256+threadIdx.x;float x=F32(a[i]);
 a[i]=bf16(x*sigmoid(x)*F32(b[i]));
}
__global__ void prepare_qk(bp a,bp norm,bp out,int base,int ring,bool rope,bool kv,bp v){
 const int h=blockIdx.x,t=blockIdx.y,j=threadIdx.x,pos=base+t;
 int i=(t*gridDim.x+h)*128+j;
 float x=F32(a[i]);
 float inv=rsqrtf(reduce(x*x)/128.f+1e-6f);
 float r=F32(bf16(F32(bf16(x*inv))*F32(norm[j])));
 if(rope){
  float theta=pos*powf(10000.f,-float(j%64)/64.f);
  float other=F32(bf16(F32(bf16(F32(a[i^64])*inv))*F32(norm[j^64])));
  r=r*cosf(theta)+(j<64?-other:other)*sinf(theta);
 }
 __syncthreads();
 if(kv){
  int idx=(pos%ring)*2048+128*h+j;
  out[idx]=bf16(r);out[idx+1024]=v[i];
 }else out[i]=bf16(r);
}
// Online softmax over committed prefix plus bidirectional draft block.
__global__ void flash_attn(bp q,bp cache,bp out,int pos,int ring,int window){
 int t=blockIdx.y,h=blockIdx.x,i=threadIdx.x;
 int lo=max(0,pos+t+1-window),hi=pos+int(gridDim.y);
 __shared__ float scores[256],qq[128];
 if(i<128)qq[i]=F32(q[(t*24+h)*128+i]);
 __syncthreads();
 float mx=-CUDART_INF_F,den=0,y=0;
 for(int a=lo;a<hi;a+=256){
  int cnt=min(256,hi-a);float best=-CUDART_INF_F;
  for(int j=i/32;j<cnt;j+=8){
   bp key=cache+((a+j)%ring)*2048+(h/3)*128;float dot=0;
   for(int k=i%32;k<128;k+=32)dot+=F32(key[k])*qq[k];
   float score=ws(dot)*0.08838834765f;
   if(!(i%32))scores[j]=score;
   best=fmaxf(best,score);
  }
  float v=fmaxf(mx,reduce(best,true)),fac=__expf(mx-v);
  float s=i<cnt?__expf(scores[i]-v):0;
  scores[i]=s;
  den=den*fac+reduce(s);mx=v;y*=fac;
  if(i<128)for(int j=0;j<cnt;j++)y+=scores[j]*F32(cache[((a+j)%ring)*2048+1024+(h/3)*128+i]);
  __syncthreads();
 }
 if(i<128)out[(t*24+h)*128+i]=bf16(y/den);
}
__global__ void tofloat(bp src,F out){
 int i=blockIdx.x*256+threadIdx.x;out[i]=F32(src[i]);
}
__global__ void makeidx(int* id){int i=blockIdx.x*256+threadIdx.x;id[i]=i;}
__global__ void walk(F values,int *index,bp hidden,bp pred,bp succ,int *seq,int t){
 int i=threadIdx.x,c=i/32,l=i%32,id=index[c],last=seq[t];
 float sum=0;
 for(int k=l;k<256;k+=32){
  float prod=F32(bf16(F32(hidden[t*256+k])*F32(pred[last*256+k])));
  sum+=prod*F32(succ[id*256+k]);
 }
 float score=F32(bf16(F32(bf16(values[c]))+F32(bf16(ws(sum)))));
 float mx=reduce(score,true);
 int win=int(-reduce(score==mx?-float(c):-32.f,true));
 if(!i)seq[t+1]=index[win];
}
struct Flash{
 map<string,bp> weights;
 bp x,res,xc,dyn,q,k,v,att,up,gate,hidden,cache[5],mask;
 F logits,sorted,hout;
 int *seq,*order,*rank;
 cudaStream_t s;
 cublasHandle_t handle;
 void* aux;size_t bytes=0;
 int ring(int l){return l==4?C+32:4128;}
 bp w(string name){return weights.at(name);}
 void load(const char *name,void* src,size_t size){
  CK(cudaSetDevice(1));auto dst=mem<bf>(size/2);CK(cudaMemcpy(dst,src,size,cudaMemcpyHostToDevice));
  weights[name]=dst;
 }
 void init(cudaStream_t stream){
  CK(cudaSetDevice(1));s=stream;
  if(cublasCreate(&handle)!=CUBLAS_STATUS_SUCCESS||cublasSetStream(handle,s)!=CUBLAS_STATUS_SUCCESS)throw runtime_error("cuBLAS initialization failed");
  x=mem<bf>(128*D);res=mem<bf>(128*D);xc=mem<bf>(16*D);dyn=mem<bf>(16*1536);
  q=mem<bf>(16*D);k=mem<bf>(128*1024);v=mem<bf>(128*1024);att=mem<bf>(16*D);
  up=mem<bf>(16*12288);gate=mem<bf>(16*12288);hidden=mem<bf>(16*256);mask=mem<bf>(D);
  for(int l=0;l<5;l++)cache[l]=mem<bf>(size_t(ring(l))*2048);
  logits=mem<float>(8*V);sorted=mem<float>(V);hout=mem<float>(8*D);
  order=mem<int>(V);rank=mem<int>(V);seq=mem<int>(16);
  makeidx<<<V/256,256,0,s>>>(order);
  CK(cub::DeviceRadixSort::SortPairsDescending(nullptr,bytes,logits,sorted,order,rank,V,0,32,s));aux=mem<B>(bytes);
 }
 void mat(bp src,string name,bp out,int rows,int in,int width){
  float a=1,b=0;
  auto rc=cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,width,rows,in,&a,w(name),CUDA_R_16BF,in,src,CUDA_R_16BF,in,&b,out,CUDA_R_16BF,width,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP);
  if(rc!=CUBLAS_STATUS_SUCCESS)throw runtime_error("cublas "+name+" "+to_string(rc));
 }
 void kv(bp src,string name,int layer,int n,int pos){
  mat(src,name+"k_proj.weight",k,n,D,1024);
  mat(src,name+"v_proj.weight",v,n,D,1024);
  prepare_qk<<<dim3(8,n),128,0,s>>>(k,w(name+"k_norm.weight"),cache[layer],pos,ring(layer),layer!=4,true,v);
 }
 void absorb(bp taps,int n,int base){
  mat(taps,"fc.weight",x,n,5*D,D);
  rmsbf<<<n,256,0,s>>>(x,w("hidden_norm.weight"),res);
  for(int l=0;l<5;l++)kv(res,"layers."+to_string(l)+".self_attn.",l,n,base);
 }
 void conv(string prefix,bp src,int side){
  if(!side)mat(x,prefix+"kernel_projection.weight",dyn,16,D,1536);
  conv4<<<dim3(12,16),256,0,s>>>(src,w(prefix+"base_kernel"),dyn,side?res:xc,side);
 }
 void propose(F embed,W output,int pos,int width){
  fill_input<<<16*12,256,0,s>>>(embed,mask,res);
  for(int l=0;l<5;l++){
   string name="layers."+to_string(l)+".", a=name+"self_attn.";
   rmsbf<<<16,256,0,s>>>(res,w(name+"input_layernorm.weight"),x);
   conv(name+"attention_conv.",x,0);
   mat(xc,a+"q_proj.weight",q,16,D,D);
   prepare_qk<<<dim3(24,16),128,0,s>>>(q,w(a+"q_norm.weight"),q,pos,0,l!=4,false,nullptr);
   kv(xc,a,l,16,pos);
   flash_attn<<<dim3(24,16),256,0,s>>>(q,cache[l],att,pos,ring(l),l==4?C+16:4096);
   mat(att,a+"o_proj.weight",x,16,D,D);
   conv(name+"attention_conv.",x,1);
   rmsbf<<<16,256,0,s>>>(res,w(name+"post_attention_layernorm.weight"),x);
   conv(name+"mlp_conv.",x,0);
   mat(xc,name+"mlp.gate_proj.weight",gate,16,D,12288);
   mat(xc,name+"mlp.up_proj.weight",up,16,D,12288);
   swiglu<<<16*48,256,0,s>>>(gate,up);
   mat(gate,name+"mlp.down_proj.weight",x,16,12288,D);
   conv(name+"mlp_conv.",x,1);
  }
  rmsbf<<<16,256,0,s>>>(res,w("norm.weight"),x);
  mat(x+D,"candidate_selector.hidden_projection.weight",hidden,width,D,256);
  tofloat<<<8*12,256,0,s>>>(x+D,hout);
  // Only speculative candidates are shortlisted. The verifier scores all V.
  constexpr int topV=65536;
  auto launch=[&](auto n){
   gemv<8,decltype(n)::value><<<dim3(topV/4),dim3(32,4),0,s>>>(output.p,hout,logits,D,topV,D/32*34,nullptr,0,false);
  };
  if(width==1)launch(integral_constant<int,1>{});
  else if(width==3)launch(integral_constant<int,4>{});
  else launch(integral_constant<int,8>{});
  for(int t=0;t<width;t++){
   size_t n=bytes;CK(cub::DeviceRadixSort::SortPairsDescending(aux,n,logits+t*topV,sorted,order,rank,topV,0,32,s));
   walk<<<1,1024,0,s>>>(sorted,rank,hidden,w("candidate_selector.predecessor_codebook"),w("candidate_selector.successor_codebook"),seq,t);
  }
 }
};
__global__ void mask_init(F x,bp dest){int i=blockIdx.x*256+threadIdx.x;dest[i]=bf16(x[i]);}
