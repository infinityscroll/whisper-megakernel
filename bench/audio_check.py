"""PCM equality and timing check for the in-process audio path. No model."""
import argparse
import hashlib
import platform
from pathlib import Path
import tempfile
from time import perf_counter_ns
import wave

import av
import numpy as np
import whisper
from wmk.audio import load_pcm
from wmk.contract import clips, revision, write_json


def run(holdout=False):
    cases = list(clips('calibration','debug','edge'))
    if holdout:
        from wmk.holdout import files
        cases.extend(files())
    rows = []
    for row, path in cases:
        a = whisper.load_audio(str(path))
        b = load_pcm(path)
        if len(b) != row['samples'] or a.tobytes() != b.tobytes():
            raise ValueError(f"PCM mismatch: {row['id']}")
        times = {'cli':[], 'in_process':[]}
        if row['split'] == 'debug':
            for i in range(5):
                loaders=[('cli',whisper.load_audio), ('in_process',load_pcm)]
                for name, fn in loaders[::1 if i%2==0 else -1]:
                    t = perf_counter_ns()
                    result = fn(str(path))
                    times[name].append((perf_counter_ns()-t)*1.e-6)
                    if result.tobytes() != b.tobytes(): raise ValueError('unstable PCM')
        rows.append(dict(clip_id=row['id'],sha256=row['sha256'],samples=len(b),
                         pcm_sha256=hashlib.sha256(b.tobytes()).hexdigest(),ms=times))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/'synthetic.wav'
        for n,rate in [(480000,16000),(480001,16000),(22050,22050)]:
            with wave.open(str(path),'wb') as f:
                f.setparams((2,2,rate,n,'NONE','uncompressed'))
                f.writeframes(b'\0'*(n*4))
            if n>480000:
                try: load_pcm(path)
                except ValueError: pass
                else: raise AssertionError('accepted overlong PCM')
            elif len(load_pcm(path)) != n*16000//rate:
                raise AssertionError('incorrect resampling')
    return dict(platform=platform.platform(),av=av.__version__,revision=revision(),status='PASS',
                boundary='480000 accepted, 480001 rejected, stereo 22050 -> mono 16000',clips=rows)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--holdout',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    result=run(args.holdout)
    write_json(args.out,result)
    print(len(result['clips']),'PCM matches, 30-second boundary passed')
