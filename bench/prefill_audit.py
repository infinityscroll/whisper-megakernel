"""Measure no-op CUDART calls the Nsight SQLite schema cannot disambiguate."""
import argparse
from contextlib import contextmanager
import ctypes
from pathlib import Path
import torch
from wmk.contract import ROOT, clips, sha, write_json
from wmk.environment import identity
from wmk.inference import Pipeline
from wmk.models import load_openai


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    _,path=next(clips('debug'))
    libpath=ROOT/'.build/current/prefill-audit.so'
    lib=ctypes.CDLL(str(libpath))
    lib.finish_recording.restype=ctypes.c_char_p
    if lib.subscribe()!=0: raise RuntimeError('CUPTI not available')
    pipe=Pipeline(load_openai())
    pipe.prepare(path).close()
    torch.cuda.synchronize()
    seq=[]
    @contextmanager
    def record():
        lib.begin_recording()
        yield
        seq.append(lib.finish_recording().decode())
    for _ in range(2):
        pipe.prepare(path,prefill_context=record()).close()
        torch.cuda.synchronize()
    if not seq[0] or seq[0]!=seq[1] or '?' in seq[0]:
        raise RuntimeError('nonrepeatable prefill API footprint')
    write_json(args.out,dict(**identity(),clip_sha256=sha(path),pattern=seq[0],repeats=2,
                             audit_sha256=sha(libpath),method='cupti-enter-v1'))
    print('prefill audit:',len(seq[0]),'runtime calls;',seq[0].count('0'),'zero-byte memset requests')


if __name__=='__main__': main()
