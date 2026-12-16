"""Build an opt-in dual 3090 add-on outside a stock QALT checkout."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

here = Path(__file__).resolve().parent
repo = here.parent

def stage(root, engine, source_only):
    if sys.platform != 'linux':
        raise SystemExit('Linux only. Keep the normal Windows launcher on Windows.')
    root = root.resolve()
    if root == repo or repo in root.parents:
        raise SystemExit('Deploy outside the checkout.')
    output = root / engine
    if output.exists() or output.is_symlink():
        raise SystemExit(f'Refusing to replace {output}')
    # base.sha256 pins the Git blobs from cd3529e, before checkout filters.
    manifest = {}
    for line in (here / 'base.sha256').read_text().splitlines():
        digest, name = line.split('  ', 1)
        source = repo / name
        if (name in manifest or source.is_symlink() or repo not in source.resolve().parents
                or not (name in ('LICENSE', 'qalt.example.json')
                        or source.parent == repo / 'src' and name == 'src/' + source.name)):
            raise SystemExit(f'Unexpected source path {name}')
        data = source.read_bytes().replace(b'\r\n', b'\n')
        if digest != hashlib.sha256(data).hexdigest():
            raise SystemExit(f'Source revision mismatch for {name}')
        manifest[name] = data
    if not {'src/core.cu', 'src/install_1214.py', 'LICENSE', 'qalt.example.json'} <= manifest.keys():
        raise SystemExit('Incomplete base.sha256 for cd3529e')
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        checkout = Path(tmp) / engine
        (checkout / 'src').mkdir(parents=True)
        for name, data in manifest.items():
            (checkout / name).write_bytes(data)
        linux = checkout / 'linux'
        linux.mkdir()
        for group in (['turbo'] if engine == 'turbo' else ['common', engine]):
            for f in sorted((here / group).iterdir()):
                if f.is_file() and f.suffix in ('.cpp', '.cuh', '.hpp', '.py', '.sh'):
                    (linux / f.name).write_bytes(f.read_bytes().replace(b'\r\n', b'\n'))
        for overlay in ['speed.diff'] + ([] if engine == 'speed' else [engine + '.diff']):
            data = (here / overlay).read_bytes().replace(b'\r\n', b'\n')
            subprocess.run(['patch', '--batch', '--forward', '--fuzz=0', '-p1'],
                           cwd=checkout, input=data, check=True)
        if not source_only:
            subprocess.run(['bash', 'linux/build.sh'], cwd=checkout, check=True)
        checkout.rename(output)
    print(f'Ready in {output}')

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    parser.add_argument('engine', nargs='?', default='turbo', choices=('turbo','speed','split'))
    parser.add_argument('--source-only', action='store_true')
    args = parser.parse_args()
    stage(args.destination, args.engine, args.source_only)
