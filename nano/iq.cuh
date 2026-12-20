// Each warp visits sixteen rows, one 32-wide quantization group at a time.
// Fold signs into IEEE sign bits before applying the fp16 scale.
__device__ __forceinline__ uint2 mag4(unsigned q,int signs,half2 s){
 unsigned a=__byte_perm(q,0x64646464,0x4140),b=__byte_perm(q,0x64646464,0x4342);
 // Spread the two low sign bits to bits 15 and 31. IQ3_S passes a
 // shifted sign word, so higher bytes must not leak into the high lane.
 unsigned ma=((signs&255u)*0x40008000u)&0x80008000u;
 unsigned mb=(((signs&255u)>>2)*0x40008000u)&0x80008000u;
 return make_uint2(h2bits(__hmul2(__hsub2(bits2h(a),bits2h(0x64006400)),s))^ma,
                   h2bits(__hmul2(__hsub2(bits2h(b),bits2h(0x64006400)),s))^mb);
}
// Both formats guarantee only two-byte alignment, even within a row.
__device__ __forceinline__ unsigned iq_word(const B* p){
 return tc::u16(p)|(tc::u16(p+2)<<16);
}
// Each lane loads eight code pairs. Four lanes share eight metadata
// words (IQ18) or eight sign words (IQ21) via quad shuffles.
template<int T> struct IQPreload {
 unsigned codes[8],meta[2],sign_words[2],scales;
 __device__ __forceinline__ void load(const B* b,int l){
  #pragma unroll
  for(int t=0;t<8;t++){
   codes[t]=tc::u16(b+2+2*(4*t+l));
  }
  if constexpr(T==18){
   meta[0]=iq_word(b+66+4*l);
   meta[1]=iq_word(b+82+4*l);
  }else{
   meta[0]=iq_word(b+66);
   meta[1]=iq_word(b+70);
   sign_words[0]=iq_word(b+74+4*l);
   sign_words[1]=iq_word(b+90+4*l);
   scales=iq_word(b+106);
  }
 }
};
template<int T> __device__ __forceinline__ uint4 iqhalf(
 int g,int l,float d_scale,const IQPreload<T>& cache){
 unsigned signs,aa,bb;float scale;
 unsigned short pair=cache.codes[g];
 if constexpr(T==18){
  unsigned meta=__shfl_sync(~0u,cache.meta[g/4],g%4,4);
  signs=(meta>>(7*l))&127;signs|=(__popc(signs)&1)<<7;
  scale=d_scale*(float(meta>>28)+.5f)*.5f;
  aa=__ldg(tc::iq3xxs_grid+(pair&255));bb=__ldg(tc::iq3xxs_grid+(pair>>8));
 }else{
  signs=__shfl_sync(~0u,cache.sign_words[g/4],g%4,4)>>(8*l);
  unsigned high=cache.meta[g/4]>>(8*(g%4)+2*l);
  unsigned nibble=(cache.scales>>(4*g))&15;
  scale=d_scale*(1+2*nibble);
  aa=__ldg(qalt::iq3s_grid+(pair&255)+256*(high&1));bb=__ldg(qalt::iq3s_grid+(pair>>8)+128*(high&2));
 }
 half2 s=__float2half2_rn(scale);
 uint2 a=mag4(aa,signs,s),c=mag4(bb,signs>>4,s);
 return make_uint4(a.x,a.y,c.x,c.y);
}
template<bool OutHalf> using IQOutput=std::conditional_t<OutHalf,half,float>;
template<bool OutHalf> __device__ __forceinline__ IQOutput<OutHalf> iq_result(float v,bool relu){
 float z=relu?act(v):v;
 if constexpr(OutHalf)return __float2half_rn(z);
 else return z;
}
template<int T,bool Wide,bool OutHalf=false,int panels=(Wide?2:1)>
__global__ void iqmma(const B* __restrict__ w,const uint4* __restrict__ x,IQOutput<OutHalf>* y,int k,int m,int pitch,int *perm,Jobs* jobs,int cols,bool relu){
 int g=blockIdx.y;
 if(g>=jobs[0].len)return;
 Jobs job=jobs[g+1];
 int lane=threadIdx.x,h=lane/4,l=lane%4,r=(blockIdx.x*4+threadIdx.y)*16;
 w+=(size_t(job.expert)*m+r+h)*pitch;
 // Up gathers token rows. Down reads the sorted intermediate directly.
 auto input=[&](int col){
  int ix=job.first+min(col,job.len-1);
  return x+(cols==1?perm[ix]/10:ix)*(k/8)+l;
 };
 const uint4* extra[panels];
 #pragma unroll
 for(int p=1;p<panels;p++)if(job.len>8*p)extra[p]=input(h+8*p);
 x=input(h);

 float d[panels][4]={};
 for(int j=0;j<k/256;j++,w+=T==18?98:110,x+=32){
  float sa=tc::f16(tc::u16(w)),sb=tc::f16(tc::u16(w+8*pitch));
  IQPreload<T> ca,cb;
  ca.load(w,l);cb.load(w+8*pitch,l);
  // Decode both IQ3_S rows before consuming their fragments. IQ3_XXS
  // keeps its original per-group decode and quad metadata shuffle.
  uint4 a_group[8],b_group[8];
  if constexpr(T==21){
   #pragma unroll
   for(int g=0;g<8;g++){
    a_group[g]=iqhalf<T>(g,l,sa,ca);
    b_group[g]=iqhalf<T>(g,l,sb,cb);
   }
  }
  #pragma unroll 8
  for(int t=0;t<8;t++){
   uint4 a,b;
   if constexpr(T==21){a=a_group[t];b=b_group[t];}
   else{a=iqhalf<T>(t,l,sa,ca);b=iqhalf<T>(t,l,sb,cb);}
   uint4 v=x[t*4];
   m16(d[0],{a.x,a.y},{b.x,b.y},v.x,v.y);
   m16(d[0],{a.z,a.w},{b.z,b.w},v.z,v.w);
   #pragma unroll
   for(int p=1;p<panels;p++)if(job.len>8*p){
    uint4 q=extra[p][32*j+4*t];
    m16(d[p],{a.x,a.y},{b.x,b.y},q.x,q.y);
    m16(d[p],{a.z,a.w},{b.z,b.w},q.z,q.w);
   }
  }
 }
 // Up stays in sorted order (also for the FP32 test reference). Only
 // down scatters back to the original slots for the ordered merge.
 #pragma unroll
 for(int p=0;p<panels;p++){
  #pragma unroll
  for(int i=0;i<2;i++){
   int c=p*8+2*l+i;
   if(c<job.len){
    int ix=job.first+c;
    int pos=(OutHalf||cols==1?ix:perm[ix])*m+r+h;
    y[pos]=iq_result<OutHalf>(d[p][i],relu);
    y[pos+8]=iq_result<OutHalf>(d[p][i+2],relu);
   }
  }
 }
}
