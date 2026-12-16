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

def stage(root, engine, source_only, *, verify=False):
    if sys.platform != 'linux' and not (verify and source_only):
        raise SystemExit('Linux only. Keep the normal Windows launcher on Windows.')
    root = root.resolve()
    if root == repo or repo in root.parents:
        raise SystemExit('Deploy outside the checkout.')
    output = root / engine
    if output.exists() or output.is_symlink():
        raise SystemExit(f'Refusing to replace {output}')
    # base.sha256 pins this release's sources before checkout filters.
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
        raise SystemExit('Incomplete base.sha256')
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
        patch = shutil.which('patch')
        if not patch and sys.platform == 'win32' and (git := shutil.which('git')):
            patch = shutil.which('patch', path=str(Path(git).parents[1] / 'usr' / 'bin'))
        if not patch:
            raise SystemExit('GNU patch is required')
        command = [patch, '--batch', '--forward', '--fuzz=0', '-p1']
        for overlay in ['speed.diff'] + ([] if engine == 'speed' else [engine + '.diff']):
            data = (here / overlay).read_bytes().replace(b'\r\n', b'\n')
            if verify:
                subprocess.run(command + ['--dry-run', '--silent'], cwd=checkout, input=data, check=True)
            subprocess.run(command, cwd=checkout, input=data, check=True)
        if verify and any(checkout.rglob('*.rej')):
            raise SystemExit(f'Patch rejects in {engine}')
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
