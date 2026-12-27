"""Verify local private evidence without unpacking it into the source tree."""
from pathlib import Path
import hashlib
import json
import tarfile

ROOT=Path(__file__).resolve().parents[1]
records=json.loads((ROOT/'results/artifacts.json').read_text())
for row in records['archives']:
    path=ROOT/row['path']
    with path.open('rb') as fp:
        digest=hashlib.file_digest(fp,'sha256').hexdigest()
    if digest!=row['sha256'] or path.stat().st_size!=row['bytes']:
        raise ValueError(f'archive mismatch: {path.name}')
    with tarfile.open(path,'r|gz') as tf:
        sums={}
        expected={}
        for entry in tf:
            if not entry.isfile(): continue
            member=Path(entry.name)
            if member.name=='index.json' and 'replays' in member.parts:
                idx=json.load(tf.extractfile(entry))
                for name,sha in idx['files'].items(): expected[member.with_name(name+'.npz')]=sha
            elif member.suffix=='.npz': sums[member]=hashlib.file_digest(tf.extractfile(entry),'sha256').hexdigest()
    if sums!=expected: raise ValueError(f'replay checksum mismatch: {path.name}')
    print(path.name,'OK;',len(sums),'verified replay files')
