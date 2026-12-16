#!/usr/bin/env python3
import hashlib,struct
import os,sys,json,ctypes as c,time,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from text import BPE,eagle_env
I=c.c_int; P=c.c_void_p; S=c.c_char_p; U=c.c_uint64
class Report(c.Structure):
 _fields_=[('ids',I*6),('weights',c.c_float*6),('v',c.c_uint32),('r',c.c_uint32),('reads',c.c_uint32),('evict',c.c_uint32),('disk',U),('upload',U),('ms',c.c_double)]
class Engine:
 def __init__(self,base,ram=24576,vram=18600,ctx=8192,graphs=True,rank=True,extra=29696):
  if not rank:raise ValueError('split requires verified expert ranking')
  self.base=base
  pack=base/'qalt-data'
  eg=json.loads((pack/'eg.json').read_text())
  self.tok=BPE(pack/'tokenizer')
  for k in list(os.environ):
   if k.startswith('TC_'):del os.environ[k]
  os.environ.update(QALT_GGUF_DIR=str(base/'model'),TC_STRIPE_0=str(pack/'map.txt'),TC_STRIPE_COUNT='1',TC_LFU='1',TC_PREFILL='8',TC_ENGRAM_PATH=str(base/'model'/Path(eg['name']).name),TC_ENGRAM_SIZE=str(eg['size']),TC_ENGRAM_KIND=str(eg['kind']),TC_ENGRAM_OFFSET=str(eg['offset']),TC_ENGRAM_ROWS=str(eg['rows']),TC_RAM_MIB=str(ram),TC_LAYER_PREFILL='1',TC_TENSOR_PREFILL='1',TC_ROOMY='1')
  os.environ["QALT_DIRECT"]="1"
  os.environ['QALT_KEEP_ROWS']='1'
  if rank:
   profile=pack/('g16.rank' if (pack/'g16.rank').is_file() else 'local.rank')
   raw=profile.read_bytes()
   if not(len(raw)==36+15360*2 and raw[:4]==b'LIN1' and hashlib.sha256(raw[36:]).digest()==raw[4:36]):raise ValueError('Invalid local rank data')
   os.environ.update(TC_PREWARM_RAM=str(profile),QALT_LOCAL_RANK="1",TC_FILL_CACHE="1",TC_PAGE_MIB=str(extra))
  if graphs:os.environ['TC_GRAPHS']='1'
  checkpoint=pack/'eagle/eagle_1214.bin'
  self.has_eagle=not os.getenv('QALT_DISABLE_EAGLE') and checkpoint.is_file() and rank
  if self.has_eagle:eagle_env(checkpoint,os.environ,argparse.ArgumentParser())
  self.lib=l=c.CDLL(str(root/'bin/libqalt_split.so'))
  def bind(name,ret,*args):
   fn=getattr(l,name);fn.argtypes=list(args);fn.restype=ret
  bind('twin_error',S)
  bind('qalt_deepseek_ram_hits',I,P,P)
  bind('qalt_split_policy',I,P,I)
  bind('qalt_split_metrics',I,P,P)
  bind('qalt_open',P,S,S,S,S,S,P,I,I,I)
  bind('qalt_close',None,P)
  bind('qalt_reset',I,P)
  bind('qalt_prefill',I,P,P,I,P,P,P)
  bind('qalt_linux_step',I,P,I,P)
  bind('qalt_set_policy',I,P,I,I,I)
  bind('qalt_draft_status',I,P,P,P)
  bind('qalt_draft',I,P,I,I,P,P)
  bind('qalt_verify',I,P,P,I,P,P)
  bind('qalt_accept',I,P,I)
  t=time.monotonic()
  self.ctx=ctx;self.logits=(c.c_float*129280)()
  self.ptr=l.qalt_open(b'deepseek41',b'DeepSeek-V4.1-Flash-1214',b'IQ2_XXS',os.fsencode(pack/'base.5090v24'),os.fsencode(pack),None,ctx,vram,ram)
  if not self.ptr:raise RuntimeError(l.twin_error())
  print('QALT ready',round(time.monotonic()-t,3),flush=True)
 def check(self,v):
  if v is False or v<0:raise RuntimeError(self.lib.twin_error())
  return v
 def counters(self):
  counters=(U*16)()
  self.check(self.lib.qalt_split_metrics(self.ptr,counters))
  hits=U();routes=U();ram=U()
  self.check(self.lib.qalt_draft_status(self.ptr,c.byref(hits),c.byref(routes)))
  self.check(self.lib.qalt_deepseek_ram_hits(self.ptr,c.byref(ram)))
  return list(counters)+[routes.value,hits.value,ram.value]
 def ask(self,prompt,n=128,mode=2,budget=-1,lookup=True,mtp=1,threshold=.85,emit=None,route="overlap",profile=False):
  if type(profile) is not bool:raise ValueError('profile must be bool')
  policy={'serial':0,'overlap':1}[route]+2*int(profile)
  self.check(self.lib.qalt_split_policy(self.ptr,policy))
  l=self.lib;d=self.ptr
  if mode==0:budget,lookup,mtp=-2,False,0
  if not (0<=mtp<=3) or not (0<=threshold<=1):raise ValueError('speculation settings')
  self.check(l.qalt_reset(d))
  self.check(l.qalt_set_policy(d,mode,budget,int(mode!=0)))
  ids=self.tok.prompt(prompt)
  if n<1 or n+len(ids)>self.ctx:raise ValueError('context')
  inp=(I*len(ids))(*ids); stats=(U*3)()
  reports=(Report*40)();gen=[]
  t=time.monotonic()
  tok=self.check(l.qalt_prefill(d,inp,len(ids),self.logits,None,stats))
  p=time.monotonic();v=r=disk=up=0
  before=self.counters()
  spec=None
  # Keep the same window kernels and audit hooks for scalar verification.
  from qwen_spec import Speculator
  spec=Speculator(self,ids,dict(spec_max=7,mtp_max=mtp if self.has_eagle else 0,spec_min_p=threshold,prompt_lookup=lookup))
  if tok!=1:
   gen.append(tok)
   if emit:emit(self.tok.raw(tok))
  while tok!=1 and len(gen)<n:
   queue=spec.batch(tok,n-len(gen))
   if 1 in queue:queue=queue[:queue.index(1)+1]
   spec.commit(queue)
   for tok in queue:
    if tok==1:break
    gen.append(tok)
    if emit:emit(self.tok.raw(tok))
  end=time.monotonic()
  txt=b''.join(self.tok.raw(i) for i in gen).decode('utf8',errors='replace')
  steps=max(0,len(gen)-1)+int(tok==1 and bool(gen))
  metrics=dict(zip(('first_layers','last_layers','handoffs','bridge_bytes','first_h2d','last_h2d','expert_disk_bytes','async_weights','router_wait_ns','engram_io','first_samples','first_overlaps','first_overlap_ns','last_samples','last_overlaps','last_overlap_ns','routes','primary_hits','ram_hits'),[a-b for a,b in zip(self.counters(),before)]))
  if metrics['first_layers']!=metrics['last_layers'] or metrics['last_layers']!=20*metrics['handoffs']:
   raise RuntimeError('split ownership mismatch')
  return dict(route=route,profile=profile,first_logits_sha256=hashlib.sha256(bytes(self.logits)).hexdigest(),split=metrics,spec=spec.metrics() if spec else None,mode=mode,budget=budget,tokens=len(ids),n=len(gen),steps=steps,pp=round(len(ids)/(p-t),3),tg=round(steps/max(end-p,1e-9),3),ttft=round(p-t,3),wall=round(end-t,3),answer=txt)
 def close(self):
  if self.ptr:self.lib.qalt_close(self.ptr);self.ptr=None
if __name__=='__main__':
 from chat import main
 main()
