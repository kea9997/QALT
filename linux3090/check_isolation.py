"""Verify the current release and stage each Linux patch stack in isolation."""
from pathlib import Path
import subprocess
import tempfile

from stage import here, repo, stage


def files(directory):
    listing = subprocess.check_output(
        ['git', 'ls-files', '--cached', '--others', '--exclude-standard', '-z', '--', directory],
        cwd=repo)
    return sorted(listing.decode('utf-8').split('\0')[:-1])


def check():
    addon = files('linux3090/')
    if len(addon) != 27:
        raise SystemExit(f'Expected 27 linux3090/ files, found {len(addon)}.')
    for name in addon:
        path = repo / name
        if (path.is_symlink() or not path.is_file() or not path.stat().st_size
                or here not in path.resolve().parents):
            raise SystemExit('Invalid add-on file: ' + name)

    sources = files('src/') + ['LICENSE', 'qalt.example.json']
    manifest = (here / 'base.sha256').read_text(encoding='utf-8').splitlines()
    if [line.partition('  ')[2] for line in manifest] != sources:
        raise SystemExit('base.sha256 must list all current sources in order.')

    # stage verifies every normalized digest before applying any overlay.
    # Split and turbo each require an already patched speed tree.
    with tempfile.TemporaryDirectory() as tmp:
        for engine in ('speed', 'split', 'turbo'):
            stage(Path(tmp), engine, source_only=True, verify=True)
    print(f'Isolation PASS: {len(addon)} add-on files, {len(sources)} source hashes, '
          'speed/split/turbo dry-run and apply with --fuzz=0.')


if __name__ == '__main__':
    check()
