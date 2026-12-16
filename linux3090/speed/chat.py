#!/usr/bin/env python3
import argparse, codecs, ctypes, json, os, sys, hashlib, struct
from pathlib import Path
from run import Engine,BPE,eagle_env
from contextlib import redirect_stdout
base=Path(__file__).resolve().parents[2]
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--check',action='store_true')
    a.add_argument('--tokens',type=int,default=512)
    a.add_argument('--mode',default='fast',choices=['exact','balanced','fast'])
    a.add_argument('--prefill',choices=('full','vram-only'),default='full')
    a.add_argument('--min-p',type=float,default=.60)
    a.add_argument('--mtp',type=int,choices=(1,2),default=1)
    a.add_argument('--route',choices=('dual','cache'),default='dual')
    a.add_argument('--ctx',type=int,choices=(8192,16384,32768,65536),default=8192)
    a.add_argument('--jsonl',action='store_true')
    a.add_argument('prompt',nargs='?')
    x=a.parse_args()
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
        l=ctypes.CDLL(str(base/'speed/bin/libqalt_speed.so'))
        assert l.qalt_open and l.qalt_linux_step and l.qalt_dual_policy and l.qalt_speed_mode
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
        print('QALT Speed OK | 7 GGUF shards |',profile,'OK | EAGLE',eagle.exists())
        return
    if x.mode=='exact':os.environ['QALT_DISABLE_EAGLE']='1'
    with redirect_stdout(sys.stderr):
        e=Engine(base,second=21000,ctx=x.ctx)
        print(f"QALT speed 1214 | ctx={x.ctx} | EAGLE={bool(e.has_eagle)} | {x.mode} | threshold={x.min_p} | depth={x.mtp} | prefill={x.prefill} | route={x.route}",file=sys.stderr)
    try:
        if x.jsonl:
            for line in sys.stdin:
                req=dict(n=x.tokens,mode=['exact','balanced','fast'].index(x.mode),budget=budget,threshold=x.min_p,mtp=x.mtp,route=x.route)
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
                row=e.ask(q,n=x.tokens,mode=['exact','balanced','fast'].index(x.mode),budget=budget,lookup=True,emit=emit,threshold=x.min_p,mtp=x.mtp,route=x.route)
                print(decoder.decode(b'',final=True))
                print(f"입력 {row['pp']:.1f} tok/s   생성 {row['tg']:.1f} tok/s   첫 토큰 {row['ttft']:.2f}초",file=sys.stderr)
            except ValueError as err:
                if str(err)!='context':raise
                print(f'입력과 출력 한도의 합을 {x.ctx}토큰 이하로 설정하세요.',file=sys.stderr)
            if x.prompt is not None:break
    finally:e.close()
if __name__=='__main__':main()
