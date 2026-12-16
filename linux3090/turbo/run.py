#!/usr/bin/env python3
import hashlib,struct
from contextlib import contextmanager
import os,sys,json,ctypes as c,time,argparse
from pathlib import Path
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
from text import BPE,eagle_env
I=c.c_int; P=c.c_void_p; S=c.c_char_p; U=c.c_uint64
class Report(c.Structure):
 _fields_=[('ids',I*6),('weights',c.c_float*6),('v',c.c_uint32),('r',c.c_uint32),('reads',c.c_uint32),('evict',c.c_uint32),('disk',U),('upload',U),('ms',c.c_double)]
TURBO_WORDS=23
# Bit order matches TurboFeatures. Send a complete mask so native graph
# dependencies cannot silently enable shared graphs or D2H capture.
FEATURES=('route_graph','fused_ffn','early_send','split_head','fixed_mmq',
          'sort_anchors','shared_graph','graph_d2h','packed_draft')
FEATURE_MASK=(1<<len(FEATURES))-1

def feature_mask(options):
 mask=values=0
 for key,value in options.items():
  if key not in FEATURES and key!='draft_chain':raise ValueError(f'unknown feature {key}')
  if type(value) is not bool:raise ValueError(f'{key} must be boolean')
  if key=='draft_chain':continue
  bit=1<<FEATURES.index(key)
  mask|=bit
  if value:values|=bit
 return mask,values

DUAL_DEFAULTS={'route_graph','packed_draft','split_head'}

def feature_environment():
 overrides={}
 for name in (*FEATURES,'draft_chain'):
  key='QALT_'+name.upper()
  if os.getenv(key,'auto') not in ('0','1','auto'):raise ValueError(f'{key} must be 0 or 1')
  if os.getenv(key,'auto')!='auto':overrides[name]=os.environ[key]=='1'
 return overrides

def feature_defaults(route,overrides):
 defaults={name:route=='dual' and name in DUAL_DEFAULTS for name in FEATURES}
 defaults['draft_chain']=False
 defaults.update(overrides)
 return defaults

@contextmanager
def opening_features(defaults):
 # The head layout is allocated during qalt_open, before the first request.
 values={'QALT_'+k.upper():str(int(v)) for k,v in defaults.items()}
 previous={key:os.getenv(key) for key in values}
 try:
  os.environ.update(values)
  yield
 finally:
  for key,value in previous.items():
   if value is None:os.environ.pop(key,None)
   else:os.environ[key]=value

def window_metrics(decode_ns,wait_ns,windows):
 return dict(decode_ns=decode_ns,windows=windows,
             ms_per_window=decode_ns/(1e6*windows) if windows else None,
             rw_ms_per_window=wait_ns/(1e6*windows) if windows else None,
             other_ms_per_window=(decode_ns-wait_ns)/(1e6*windows) if windows else None)

def validate_tau(value):
 value=float(value)
 if not .35<=value<=.70:raise ValueError('ram_tau must be in [0.35,0.70]')
 return value

def backing_options(parser):
 parser.add_argument('--ram-tau',type=validate_tau,help='Fast mode RAM routing threshold (default 0.55)')
 parser.add_argument('--pin-mib','--pin',type=int,help='Auto caps pinned RAM at 88064 MiB with 24576 MiB headroom. 98304 is for idle hosts only.')
 for name in ('primary','peer'):
  parser.add_argument(f'--{name}-backing',type=int,metavar='0..384')

def set_backing(args,parser):
 for name in ('primary','peer'):
  value=getattr(args,name+'_backing')
  if value is not None:
   if not 0<=value<=384:parser.error(f'--{name}-backing must be in [0,384]')
   os.environ[f'QALT_{name.upper()}_BACKING']=str(value)

def budgets(available,ram,pin):
 # MemAvailable is in MiB. C++ checks it again after mandatory workspaces.
 safe=max(0,available-14336)
 total=min(safe,98304) if ram=='auto' else min(safe,98304,int(ram))
 locked=min(total,max(0,available-24576),88064) if pin=='auto' else min(total,int(pin))
 if total<=0 or locked<0:raise ValueError('invalid or insufficient host RAM')
 return total,locked

def turbo_metrics(delta,profile):
 result=dict(pinned_misses=delta[0],pageable_misses=delta[1],gpu0_misses=delta[2],gpu1_misses=delta[3],
             layer_miss_hist=delta[4:8],gpu0_resident_experts=delta[8],gpu1_resident_experts=delta[9],
             pinned_h2d_count=delta[10],pageable_h2d_count=delta[11],
             gpu0_admissions=delta[18],gpu1_admissions=delta[19],
             gpu0_adaptive=delta[20],gpu1_adaptive=delta[21],peer_readback_bytes=delta[22])
 if profile:
  for gpu in range(2):
   for i,key in enumerate(('dma_ns','dma_wait_ns','resident_overlap_ns')):
    result[f'gpu{gpu}_{key}']=delta[12+3*gpu+i]
 return result

class Engine:
 def __init__(self,base,ram=None,vram=None,ctx=8192,graphs=True,pin=None,second=None,route="dual"):
  self.base=base
  self.overrides=feature_environment()
  self.route=route
  pack=base/'qalt-data'
  eg=json.loads((pack/'eg.json').read_text())
  self.tok=BPE(pack/'tokenizer')
  available=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))//1024
  if vram is None:vram=os.getenv('QALT_VRAM_MIB','auto')
  vram=1048576 if vram=='auto' else int(vram)
  if not 4096<=vram<=1048576:raise ValueError('invalid GPU0 cache ceiling')
  if pin is None:pin=os.getenv('TC_PIN_MIB','auto')
  auto_pin=pin=='auto'
  ram,pin=budgets(available,os.getenv('TC_RAM_MIB','auto') if ram is None else ram,pin)
  if second is None:second=os.getenv('QALT_SECOND_MIB','auto')
  self.miss_route=os.getenv('QALT_MISS_ROUTE','dual')
  self.profile=os.getenv('QALT_PROF_EVENTS')=='1'
  for k in list(os.environ):
   if k.startswith('TC_'):del os.environ[k]
  os.environ.update(QALT_GGUF_DIR=str(base/'model'),TC_STRIPE_0=str(pack/'map.txt'),TC_STRIPE_COUNT='1',TC_LFU='1',TC_PREFILL='8',TC_ENGRAM_PATH=str(base/'model'/Path(eg['name']).name),TC_ENGRAM_SIZE=str(eg['size']),TC_ENGRAM_KIND=str(eg['kind']),TC_ENGRAM_OFFSET=str(eg['offset']),TC_ENGRAM_ROWS=str(eg['rows']),TC_RAM_MIB=str(ram),TC_LAYER_PREFILL='1',TC_TENSOR_PREFILL='1',TC_ROOMY='1')
  os.environ["QALT_DIRECT"]="1"
  os.environ["QALT_DUAL_ENGINE"]="1"
  os.environ["TC_ADMISSION"]="1"
  os.environ.update(QALT_KEEP_ALL='1',TC_PIN_MIB='auto' if auto_pin else str(pin))
  if not os.getenv('QALT_COLD_ROWS'):os.environ['QALT_KEEP_ROWS']='1'
  profile=pack/('g16.rank' if (pack/'g16.rank').is_file() else 'local.rank')
  raw=profile.read_bytes()
  if not(len(raw)==36+15360*2 and raw[:4]==b'LIN1' and hashlib.sha256(raw[36:]).digest()==raw[4:36]):raise ValueError('Invalid local rank data')
  os.environ.update(TC_PREWARM_RAM=str(profile),QALT_LOCAL_RANK="1",TC_FILL_CACHE="1",QALT_SECOND_MIB=str(second))
  if graphs:os.environ['TC_GRAPHS']='1'
  checkpoint=pack/'eagle/eagle_1214.bin'
  self.has_eagle=not os.getenv('QALT_DISABLE_EAGLE') and checkpoint.is_file()
  if self.has_eagle:eagle_env(checkpoint,os.environ,argparse.ArgumentParser())
  self.lib=l=c.CDLL(str(root/'bin/libqalt_turbo.so'))
  def bind(name,ret,*args):
   fn=getattr(l,name);fn.argtypes=list(args);fn.restype=ret
  bind('twin_error',S)
  bind('qalt_deepseek_ram_hits',I,P,P)
  bind('qalt_dual_policy',I,P,I)
  bind('qalt_speed_metrics',I,P,P)
  bind('qalt_turbo_metrics',I,P,P,I)
  bind('qalt_turbo_expert_state',I,P,I)
  bind('qalt_turbo_features',I,P,c.c_uint,c.c_uint)
  if l.qalt_turbo_features(None,0,0)!=FEATURE_MASK or l.qalt_turbo_metrics(None,None,0)!=TURBO_WORDS:
   raise RuntimeError('Turbo ABI mismatch')
  bind('qalt_speed_mode',I,P,I,I)
  bind('qalt_open',P,S,S,S,S,S,P,I,I,I)
  bind('qalt_close',None,P)
  bind('qalt_reset',I,P)
  bind('qalt_prefill',I,P,P,I,P,P,P)
  bind('qalt_linux_step',I,P,I,P)
  bind('qalt_set_policy',I,P,I,I,I)
  bind('qalt_draft_status',I,P,P,P)
  bind('qalt_draft',I,P,I,I,P,P)
  bind('qalt_draft_chain',I,P,I,I,c.c_double,P,P)
  bind('qalt_ram_tau',I,P,c.c_float)
  bind('qalt_verify',I,P,P,I,P,P)
  bind('qalt_accept',I,P,I)
  t=time.monotonic()
  self.ctx=ctx;self.logits=(c.c_float*129280)()
  with opening_features(feature_defaults(route,self.overrides)):
   self.ptr=l.qalt_open(b'deepseek41',b'DeepSeek-V4.1-Flash-1214',b'IQ2_XXS',os.fsencode(pack/'base.5090v24'),os.fsencode(pack),None,ctx,vram,ram)
  if not self.ptr:raise RuntimeError(l.twin_error())
  print('QALT ready',round(time.monotonic()-t,3),flush=True)
 def check(self,v):
  if v is False or v<0:raise RuntimeError(self.lib.twin_error())
  return v
 def counters(self):
  counters=(U*14)()
  self.check(self.lib.qalt_speed_metrics(self.ptr,counters))
  hits=U();routes=U();ram=U()
  self.check(self.lib.qalt_draft_status(self.ptr,c.byref(hits),c.byref(routes)))
  self.check(self.lib.qalt_deepseek_ram_hits(self.ptr,c.byref(ram)))
  turbo=(U*TURBO_WORDS)()
  self.check(self.lib.qalt_turbo_metrics(self.ptr,turbo,TURBO_WORDS))
  return list(counters)+[routes.value,hits.value,ram.value]+list(turbo)
 def ask(self,prompt,n=128,mode=2,budget=-1,lookup=True,mtp=None,threshold=.60,emit=None,route=None,two=False,cpu=0,adaptive=False,ram_tau=None,expert_state=None,**features):
  if expert_state not in (None,'save','restore'):raise ValueError('expert_state must be save or restore')
  if route is None:route=self.route
  options=feature_defaults(route,self.overrides)
  options.update(features)
  mask,values=feature_mask(options)
  chain=options['draft_chain']
  policy={'cache':0,'dual':1,'audit':2}[route]
  self.check(self.lib.qalt_dual_policy(self.ptr,policy))
  if cpu and (not mode or route=='audit'):raise ValueError('CPU experiment is fast/balanced only')
  self.check(self.lib.qalt_speed_mode(self.ptr,int(two),cpu))
  l=self.lib;d=self.ptr
  if not isinstance(adaptive,bool):raise ValueError('adaptive must be boolean')
  if mtp is None:mtp=3 if adaptive else 1
  if mode==0:budget,lookup,mtp=-2,False,0
  if not mtp or not self.has_eagle:
   bit=1<<FEATURES.index('packed_draft')
   mask|=bit
   values&=~bit
  if not (0<=mtp<=3) or not (0<=threshold<=1):raise ValueError('speculation settings')
  self.check(l.qalt_reset(d))
  if expert_state:self.check(l.qalt_turbo_expert_state(d,int(expert_state=='save')))
  self.check(l.qalt_set_policy(d,mode,budget,int(mode!=0)))
  active=self.check(l.qalt_turbo_features(d,mask,values))
  enabled={key:bool(active&(1<<i)) for i,key in enumerate(FEATURES)}
  enabled['draft_chain']=bool(chain and self.has_eagle and mtp)
  if not mode:enabled['fixed_mmq']=False
  if mode==2 and ram_tau is not None:
   ram_tau=validate_tau(ram_tau)
   self.check(l.qalt_ram_tau(d,ram_tau))
  ids=self.tok.prompt(prompt)
  if n<1 or n+len(ids)>self.ctx:raise ValueError('context')
  from qwen_spec import Speculator
  inp=(I*len(ids))(*ids); stats=(U*3)()
  gen=[]
  t=time.monotonic_ns()
  tok=self.check(l.qalt_prefill(d,inp,len(ids),self.logits,None,stats))
  p=time.monotonic_ns()
  before=self.counters()
  spec=Speculator(self,ids,dict(spec_max=7,mtp_max=mtp if self.has_eagle else 0,spec_min_p=threshold,prompt_lookup=lookup,adaptive=adaptive,draft_chain=chain))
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
  end=time.monotonic_ns()
  txt=b''.join(self.tok.raw(i) for i in gen).decode('utf8',errors='replace')
  steps=max(0,len(gen)-1)+int(tok==1 and bool(gen))
  after=self.counters()
  delta=[a-b for a,b in zip(after,before)]
  # Adaptive capacities are gauges at indices 20 and 21 of the Turbo block.
  delta[17+20:17+22]=after[17+20:17+22]
  metrics=dict(zip(('batches','experts','vectors','weight_bytes','bridge_bytes','audited','expert_disk_bytes','expert_h2d','cpu_experts','cpu_join_us','router_wait_ns','bypasses','engram_wait_ns','engram_io','routes','primary_hits','ram_hits'),delta[:17]))
  metrics.update(turbo_metrics(delta[17:],self.profile))
  timing=window_metrics(end-p,metrics['router_wait_ns'],spec.steps)
  return dict(features=enabled,expert_state=expert_state,timing=timing,
              ram_tau=(.55 if ram_tau is None else ram_tau) if mode==2 else None,
              route=route,miss_route=self.miss_route,two=two,cpu=cpu,dual=metrics,spec=spec.metrics(),
              mode=mode,budget=budget,tokens=len(ids),n=len(gen),steps=steps,
              pp=round(1e9*len(ids)/max(p-t,1),3),tg=round(1e9*steps/max(end-p,1),3),
              ttft=round((p-t)/1e9,3),wall=round((end-t)/1e9,3),answer=txt)
 def close(self):
  if self.ptr:self.lib.qalt_close(self.ptr);self.ptr=None
def main():
 a=argparse.ArgumentParser()
 a.add_argument('--base',type=Path,default=root.parent)
 a.add_argument('--ram',default=None);a.add_argument('--second',default=None)
 a.add_argument('--vram',type=int);a.add_argument('--ctx',type=int,default=8192)
 a.add_argument('--route',choices=('dual','cache','audit'),default='dual')
 a.add_argument('--no-graphs',action='store_true')
 backing_options(a)
 a.add_argument('--adaptive-eagle',action=argparse.BooleanOptionalAction,default=False,help='Adapt EAGLE depth up to 3 (default: fixed depth 1)')
 x=a.parse_args()
 set_backing(x,a)
 e=Engine(x.base.resolve(),x.ram,x.vram,x.ctx,not x.no_graphs,x.pin_mib,x.second,route=x.route)
 try:
  for line in sys.stdin:
   request=json.loads(line)
   request.setdefault('adaptive',x.adaptive_eagle)
   request.setdefault('ram_tau',x.ram_tau)
   print(json.dumps(e.ask(**request),ensure_ascii=False),flush=True)
 finally:e.close()
if __name__=='__main__':main()
