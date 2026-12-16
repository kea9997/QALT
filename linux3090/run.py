"""Opt-in CLI for a prepared IQ2_XXS 1214 Linux installation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('deployment',type=Path)
    parser.add_argument('options', nargs=argparse.REMAINDER,
                        help='[turbo|speed|split] followed by chat options (default turbo)')
    args=parser.parse_args()
    engines=('turbo','speed','split')
    args.engine=args.options.pop(0) if args.options and args.options[0] in engines else 'turbo'
    if sys.platform!='linux':
        parser.error('Use the stock launcher on Windows.')
    try:
        rows=subprocess.check_output(['nvidia-smi','--query-gpu=name,memory.free',
                                      '--format=csv,noheader,nounits'],text=True).splitlines()
        cards=[row.rsplit(',',1) for row in rows]
    except (FileNotFoundError, subprocess.CalledProcessError):
        if '--check' not in args.options:
            raise
        cards=[[line.split(':',1)[1].strip()] for f in Path('/proc/driver/nvidia/gpus').glob('*/information')
               for line in f.read_text().splitlines() if line.startswith('Model:')]
    if [c[0] for c in cards]!=['NVIDIA GeForce RTX 3090']*2:
        parser.error('Expected exactly two RTX 3090 devices.')
    if '--check' not in args.options and '--help' not in args.options:
        free=[int(c[1]) for c in cards]
        mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines()
                     if x.startswith('MemAvailable:')))
        if free[0]<22400 or free[1]<23000 or mem<108*1024*1024:
            parser.error('Check free VRAM and RAM before starting a model.')
    base=args.deployment.resolve()
    script=base/args.engine/'linux/chat.py'
    if not script.is_file():
        parser.error('Build this engine with stage.py first.')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='1,0',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if args.engine=='speed':
        env['QALT_WARM_PEER']='1'
    os.execve(sys.executable,[sys.executable,'-u',str(script),*args.options],env)

if __name__=='__main__':
    main()
