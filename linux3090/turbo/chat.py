#!/usr/bin/env python3
import argparse, codecs, ctypes, json, os, sys, hashlib, struct
from pathlib import Path
from run import Engine,BPE,eagle_env,Report,TURBO_WORDS,FEATURE_MASK,backing_options,set_backing,feature_environment
from contextlib import redirect_stdout
base=Path(__file__).resolve().parents[2]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--check',action='store_true')
    a.add_argument('--tokens',type=int,default=512)
    a.add_argument('--mode',default='fast',choices=['exact','balanced','fast'])
    a.add_argument('--prefill',choices=('full','vram-only'),default='full')
    a.add_argument('--min-p',type=float,default=.60)
    a.add_argument('--mtp',type=int,choices=(1,2,3))
    a.add_argument('--route',choices=('dual','cache','audit'),default='dual',help='Dual enables split head, route graph and packed EAGLE draft by default')
    a.add_argument('--ctx',type=int,choices=(8192,16384,32768,65536),default=8192)
    a.add_argument('--miss-route',choices=('dual','gpu0','gpu1'),default=os.getenv('QALT_MISS_ROUTE','dual'))
    a.add_argument('--eagle',action=argparse.BooleanOptionalAction,default=True)
    a.add_argument('--prof-events',action='store_true',default=os.getenv('QALT_PROF_EVENTS')=='1')
    a.add_argument('--jsonl',action='store_true')
    a.add_argument('prompt',nargs='?')
    backing_options(a)
    a.add_argument('--adaptive-eagle',action=argparse.BooleanOptionalAction,default=False,help='Adapt EAGLE depth up to 3 (default: fixed depth 1)')
    x=a.parse_args()
    set_backing(x,a)
    try:feature_environment()
    except ValueError as error:a.error(str(error))
    budget=0 if x.prefill=='vram-only' else -2
    data=base/'qalt-data'
    if x.check:
        files=json.loads((base/'files.json').read_text())
        assert len(files)==7 and all((base/'model'/name).stat().st_size==item['size'] for name,item in files.items())
        assert (data/'base.5090v24').stat().st_size==6318510080
        profile='g16.rank' if (data/'g16.rank').is_file() else 'local.rank'
        r=(data/profile).read_bytes()
        assert r[:4]==b'LIN1' and hashlib.sha256(r[36:]).digest()==r[4:36] and sorted(struct.unpack('<15360H',r[36:]))==list(range(15360))
        t=BPE(data/'tokenizer')
        assert len(t.names)==len(t.vocab) and all(i in t.names for i in (0,128803,128804,128822))
        l=ctypes.CDLL(str(base/'turbo/bin/libqalt_turbo.so'))
        symbols="""twin_error qalt_open qalt_close qalt_reset qalt_prefill qalt_linux_step
                   qalt_speed_metrics qalt_speed_mode qalt_dual_policy qalt_deepseek_ram_hits
                   qalt_set_policy qalt_draft_status qalt_draft qalt_draft_chain qalt_ram_tau qalt_verify qalt_accept qalt_turbo_metrics qalt_turbo_features qalt_turbo_expert_state"""
        for symbol in symbols.split():getattr(l,symbol)
        l.qalt_turbo_metrics.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int]
        l.qalt_turbo_features.argtypes=[ctypes.c_void_p,ctypes.c_uint,ctypes.c_uint]
        if l.qalt_turbo_features(None,0,0)!=FEATURE_MASK:raise RuntimeError('Turbo feature mismatch')
        if ctypes.sizeof(Report)!=88 or l.qalt_turbo_metrics(None,None,0)!=TURBO_WORDS:
            raise RuntimeError('Turbo ABI mismatch')
        eagle=data/'eagle/eagle_1214.bin'
        if eagle.exists():eagle_env(eagle,{},a)
        manifest=base/'G16-SHA256SUMS'
        if manifest.exists():
            for line in manifest.read_text().splitlines():
                expected,name=line.split(None,1)
                with (base/name).open('rb') as f:
                    if hashlib.file_digest(f,'sha256').hexdigest()!=expected:raise ValueError(f'G16 checksum mismatch: {name}')
            if not (data/'g16.rank').exists() or (data/'hot_experts_general.bin').read_bytes()[36:]!=r[36:]:
                raise ValueError('G16 rank mismatch')
        print(f'QALT Turbo OK | {len(symbols.split())} symbols | Report=88 | turbo_metrics={TURBO_WORDS} | 7 GGUF shards |',profile,'OK | EAGLE',eagle.exists())
        return
    if x.mode=='exact' and x.prefill=='vram-only':a.error('exact requires full prefill')
    if not 0<=x.min_p<=1 or not 1<=x.tokens<x.ctx:a.error('invalid probability or token limit')
    if x.mode=='exact' or not x.eagle:os.environ['QALT_DISABLE_EAGLE']='1'
    os.environ.update(QALT_MISS_ROUTE=x.miss_route,QALT_PROF_EVENTS=str(int(x.prof_events)))
    with redirect_stdout(sys.stderr):
        e=Engine(base,ctx=x.ctx,pin=x.pin_mib,route=x.route)
        print(f"QALT turbo 1214 | ctx={x.ctx} | EAGLE={bool(e.has_eagle)} | {x.mode} | threshold={x.min_p} | depth={x.mtp or (3 if x.adaptive_eagle else 1)} | adaptive={x.adaptive_eagle} | prefill={x.prefill} | route={x.route} | miss_route={x.miss_route} | prof_events={x.prof_events}",file=sys.stderr)
    try:
        if x.jsonl:
            for line in sys.stdin:
                req=dict(n=x.tokens,mode=['exact','balanced','fast'].index(x.mode),budget=budget,threshold=x.min_p,mtp=x.mtp,route=x.route,adaptive=x.adaptive_eagle,ram_tau=x.ram_tau)
                req.update(json.loads(line))
                print(json.dumps(e.ask(**req),ensure_ascii=False),flush=True)
            return
        print('QALT 1214 | '+x.mode+' | 독립 질문 모드 | 종료 /exit',file=sys.stderr)
        while True:
            try:q=x.prompt if x.prompt is not None else input('질문 > ')
            except EOFError:break
            if q.strip()=='/exit':break
            if not q.strip():
                if x.prompt is not None:break
                continue
            decoder=codecs.getincrementaldecoder('utf8')('replace')
            def emit(b):
                print(decoder.decode(b),end='',flush=True)
            try:
                row=e.ask(q,n=x.tokens,mode=['exact','balanced','fast'].index(x.mode),budget=budget,lookup=True,emit=emit,threshold=x.min_p,mtp=x.mtp,route=x.route,adaptive=x.adaptive_eagle,ram_tau=x.ram_tau)
                print(decoder.decode(b'',final=True))
                print(f"입력 {row['pp']:.1f} tok/s   생성 {row['tg']:.1f} tok/s   첫 토큰 {row['ttft']:.2f}초",file=sys.stderr)
            except ValueError as err:
                if str(err)!='context':raise
                print(f'입력과 출력 한도의 합을 {x.ctx}토큰 이하로 설정하세요.',file=sys.stderr)
            if x.prompt is not None:break
    finally:e.close()
if __name__=='__main__':main()
