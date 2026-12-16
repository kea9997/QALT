"""Record or verify the actual single-GPU installation without launching a model."""
from pathlib import Path
import argparse, json, hashlib
def snapshot(root):
    paths=[root/'qalt.cmd',root/'bin/v5090_core.dll',root/'qalt.json']
    paths.extend(p for p in sorted((root/'src').iterdir()) if p.is_file() and p.suffix in {'.py','.cu','.cuh','.h','.hpp','.cpp','.cmd','.rs'})
    if not (root/'src/core.cu').is_file():raise FileNotFoundError('src/core.cu')
    return {p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path,help='Original Windows QALT folder')
    action=p.add_mutually_exclusive_group(required=True)
    action.add_argument('--save',type=Path)
    action.add_argument('--compare',type=Path)
    a=p.parse_args()
    now=snapshot(a.root.resolve())
    if a.save:
        with a.save.open('x',encoding='utf-8') as f:json.dump(now,f,indent=2)
        print('Saved SHA-256 hashes of',len(now),'files')
        return
    prev=json.loads(a.compare.read_text(encoding='utf-8'))
    changed=sorted(k for k in set(now)|set(prev) if now.get(k)!=prev.get(k))
    if changed:raise SystemExit('Single GPU files differ: '+', '.join(changed))
    print('Single GPU files identical:',len(now))
if __name__=='__main__':main()
