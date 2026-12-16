"""Verify the Linux release against the pinned Windows and engine sources."""
import hashlib
from pathlib import Path
import subprocess

BASE = 'cd3529eafa1286a544736ed17325509d2a2633b5'
PUBLIC_DOCS = {'.gitignore', 'README.md', 'README_KO.md', 'docs/LINUX_MULTIGPU.md'}
REPO = Path(__file__).resolve().parents[1]


def git(*args):
    return subprocess.check_output(['git', *args], cwd=REPO)


def check():
    if subprocess.run(['git', 'cat-file', '-e', BASE + '^{commit}'], cwd=REPO,
                      stderr=subprocess.DEVNULL).returncode:
        raise SystemExit(f'Missing base commit {BASE}. Fetch the full Git history first.')

    # A downloaded add-on can still be untracked before the first git add.
    untracked = set(git('ls-files', '--others', '--exclude-standard', '-z', '--',
                        'linux3090/').decode().split('\0')[:-1])
    for scope in (['--cached'], []):
        changes = git('diff', *scope, '--no-renames', '--name-status', '-z', BASE, '--')
        fields = changes.decode().split('\0')[:-1]
        additions = 0
        for status, name in zip(fields[::2], fields[1::2]):
            if status == 'A' and name.startswith('linux3090/'):
                additions += 1
            elif status != 'M' or name not in PUBLIC_DOCS:
                raise SystemExit(f'Unexpected change relative to {BASE[:7]}: {status} {name}')
        if not scope:
            additions += len(untracked)
        if additions != 27 and not (scope and additions == 0 and len(untracked) == 27):
            raise SystemExit(f'Expected 27 linux3090/ additions, found {additions}.')
        git('diff', *scope, '--check', BASE, '--')

    upstream = set(git('ls-tree', '-r', '-z', '--name-only', BASE).decode().split('\0')[:-1])
    protected = upstream - PUBLIC_DOCS
    for name in sorted(protected):
        path = REPO / name
        # Apply the checkout filters, including CRLF for Windows scripts.
        expected = git('cat-file', '--filters', BASE + ':' + name)
        if path.is_symlink() or not path.is_file() or path.read_bytes() != expected:
            raise SystemExit('Checkout differs from upstream: ' + name)

    sources = sorted(n for n in upstream if n.startswith('src/')) + ['LICENSE', 'qalt.example.json']
    manifest = ''.join(hashlib.sha256(git('show', BASE + ':' + name)).hexdigest() + '  ' + name + '\n'
                       for name in sources)
    if (REPO / 'linux3090/base.sha256').read_text() != manifest:
        raise SystemExit('base.sha256 does not match the pinned upstream sources.')
    print(f'Isolation PASS against {BASE[:7]}: {additions} additions under linux3090/.')
    if untracked:
        print(f'Working tree only: {len(untracked)} Linux files still untracked.')
    print(f'Byte-identical protected files: {len(protected)}/{len(protected)}. '
          f'Verified {len(sources)} source hashes.')


if __name__ == '__main__':
    check()
