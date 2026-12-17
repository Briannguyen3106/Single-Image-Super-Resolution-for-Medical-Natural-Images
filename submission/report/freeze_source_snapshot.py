"""Record an exact content-addressed snapshot before the final submission commit.

Excludes generated PDFs, temporary LaTeX files, caches, and this receipt itself.
Never represents an uncommitted working tree as a Git commit.
"""
from pathlib import Path
import subprocess
import hashlib
import json

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RECEIPT = HERE / 'source_snapshot.json'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    paths = set()
    for scope in ('data/splits', 'local_sr', 'training', 'tools', 'models', 'submission/results', 'tests'):
        for p in (ROOT/scope).rglob('*'):
            if p.is_file() and not set(p.parts) & {'__pycache__', '.pytest_cache'} and p.suffix not in ('.pyc', '.pyo'):
                paths.add(p)
    for scope in ('sections','figures'):
        paths.update(p for p in (HERE/scope).rglob('*') if p.is_file())
    paths.update(p for p in HERE.iterdir() if p.is_file() and p.suffix in ('.tex','.py','.ps1','.md'))
    paths.update(ROOT/p for p in ('README.md','requirements-evaluation.txt','requirements-local-web.txt',
                 'start_local_web.cmd','submission/report/evidence_manifest.json')
                 if (ROOT/p).is_file())
    manifest = json.loads((HERE/'evidence_manifest.json').read_text('utf-8'))
    paths.update(ROOT/s['path'] for s in manifest['sources']
                 if 'git_revision' not in s and (ROOT/s['path']).is_file())
    tracked = set(subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT, text=True).split("\0"))
    paths = {p for p in paths if p.relative_to(ROOT).as_posix() in tracked}
    entries = {p.relative_to(ROOT).as_posix():sha(p) for p in sorted(paths)}
    content_id = hashlib.sha256(json.dumps(entries,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    head = subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
    receipt = {'base_git_revision':head,'content_sha256':content_id,'files':entries,
               'note':'Content-addressed working-tree snapshot. Final submission commit/tag is separate; this is not a Git commit ID.'}
    RECEIPT.write_text(json.dumps(receipt,indent=2)+'\n',encoding='utf-8')
    print(f'Frozen {len(entries)} files; SHA256 {content_id}')


if __name__ == '__main__': main()
