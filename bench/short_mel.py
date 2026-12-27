"""Probe the shorter silent extension, never using evaluation recordings or changing the oracle."""
import argparse
from hashlib import sha256
import importlib.metadata
from pathlib import Path
from statistics import median
from time import perf_counter_ns

from wmk.audio import load_pcm
from wmk.contract import ROOT, clips, sha, write_json
from wmk.short_mel import segment


def run(doc):
    import torch
    import whisper
    import numpy as np

    torch.set_num_threads(1)
    rng = np.random.default_rng(20261227)
    if importlib.metadata.version('openai-whisper') != '20250625':
        raise ValueError('wrong OpenAI implementation')
    doc.update(torch=str(torch.__version__), whisper='20250625',
               source_sha256=sha(ROOT/'python/wmk/short_mel.py'), harness_sha256=sha(Path(__file__)))

    def original(x):
        mel = whisper.log_mel_spectrogram(x,n_mels=128,padding=480000)
        return whisper.pad_or_trim(mel[:,:min(mel.shape[-1]-3000,3000)],3000)

    def check(label, x, *, timed=False):
        reference, candidate = original(x), segment(x)
        row = dict(label=label, samples=len(x), pcm_sha256=sha256(x.astype('<f4',copy=False).tobytes()).hexdigest(),
                   fp32_changes=int((reference.view(torch.int32)!=candidate.view(torch.int32)).sum()),
                   fp16_changes=int((reference.half().view(torch.int16)!=candidate.half().view(torch.int16)).sum()))
        doc['records'].append(row)
        if (reference.shape != (128,3000) or row['fp32_changes'] or row['fp16_changes']
                or not torch.isfinite(reference).all().item()):
            raise AssertionError(f'mel mismatch: {row}')
        if timed:
            t={'original':[],'short':[]}
            for i in range(12):
                for name,fn in [('original',original),('short',segment)][::1 if i%2 else -1]:
                    start=perf_counter_ns()
                    fn(x)
                    t[name].append((perf_counter_ns()-start)/1e6)
            row.update(cpu_ms=t,median_ms={k:median(v) for k,v in t.items()})
            print(label,row['median_ms'],flush=True)
    for c,path in clips('debug'):
        check(c['id'],load_pcm(path),timed=True)
    for length in (1,159,160,319,640,16000,479999,480000):
        x=np.zeros(length,np.float32)
        check('zeros',x)
        x[-1]=1
        check('last-impulse',x)
        x[0]=-1
        check('both-ends',x)
    # Each possible final hop alignment, near zero and spread across the 30 s window.
    for i in range(160):
        for n in ((i or 160), int(rng.integers(1,2999))*160+i):
            check('noise',rng.standard_normal(n,dtype=np.float32)*.03)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('out',type=Path)
    args=p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    doc=dict(status='INCOMPLETE', records=[], scope='CPU mel only; no GPU, decoding or quality claim')
    try:
        run(doc)
        doc['status']='PASS'
        print(len(doc['records']), 'arrays matched every FP32 and FP16 bit')
    except BaseException as exc:
        doc.update(status='FAIL',error=repr(exc))
        raise
    finally:
        write_json(args.out,doc)
