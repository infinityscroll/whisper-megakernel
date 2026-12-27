"""CPU-only audit of the retained decoder's cuobjdump output, not a timing tool."""
import collections
import hashlib
import json
from pathlib import Path
import re
import statistics
import tarfile

root = Path(__file__).resolve().parents[1]
evidence = root / 'results/selected'
archive = root / '.artifacts/pro6000/retained.tgz'
run = json.loads((evidence/'environment.json').read_text())
with tarfile.open(archive) as tf:
    so, = [n for n in tf.getnames() if re.search(r'/_wmk[^/]+\.so$', n)]
    digest = hashlib.sha256(tf.extractfile(so).read()).hexdigest()
    if digest != run['binary_sha256']:
        raise ValueError('binary identity mismatch')
    text = tf.extractfile(str(Path(so).with_name('release.sass'))).read().decode()
body, = [f for f in text.split('Function : ') if 'wmk_decoder_rangeILi1280ELi64' in f[:100]]
ins = re.findall(r'/\*([0-9a-f]+)\*/\s+(?:@!?P\d+\s+)?([A-Z][^;\n]+);', body)
counts = collections.Counter(op.split()[0] for _,op in ins)
print(run['device'],digest,len(ins),'static instructions')
for name in ('LDG.E','LDG.E.U16','FFMA','SHFL.DOWN','BAR.SYNC.DEFER_BLOCKING','MEMBAR.ALL.GPU','ATOM.E.ADD.STRONG.GPU'):
    print(name,counts[name])
for addr,op in ins:
    if 0x1c20 <= int(addr,16) <= 0x1d30: print(addr,op)


def medians(block,mode):
    groups=collections.defaultdict(list)
    for line in (evidence/block/'timings.jsonl').read_text().splitlines():
        row=json.loads(line)
        if row['mode']==mode:
            if row['binary_sha256']!=digest: raise ValueError('mixed binaries')
            groups[row['clip_id']].append(row)
    return list(groups.values())


full=medians('fusion','full')
external=medians('controls','faster-whisper')
if len(full)!=2 or len(external)!=2: raise ValueError('two-clip arithmetic only')
fixed=statistics.mean(statistics.median(r['latency_ms']-r['cached_ms'] for r in g) for g in full)
steps=statistics.mean(g[0]['steps'] for g in full)
fw=statistics.mean(statistics.median(r['latency_ms'] for r in g) for g in external)
print('Diagnostic only: fixed overhead estimate ms, mean steps, parity and 20% target ms/step:',
      fixed,steps,(fw-fixed)/steps,(.8*fw-fixed)/steps)
