"""Post-hoc process-isolation sensitivity, not a replacement for the preregistered pilot.

Launch two long-lived workers. Each child times only its own inference, and
does not request the other engine. Record actual transitive imports. Controller traffic and logging are outside.
"""
import argparse
import ctypes
import gc
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import time

from wmk.contract import read_json, revision, sha, write_json
from wmk.holdout import files, HOLDOUT
from wmk.options import FASTER


def emit(obj):
    print(json.dumps(obj, allow_nan=False), flush=True)


def worker(name):
    if name=='full':
        import torch
        from wmk.environment import configure, identity
        from wmk.inference import Pipeline
        from wmk.models import load_openai
        configure()
        pipe=Pipeline(load_openai())
        metadata=identity()
        sync=torch.cuda.synchronize
        def inference(path):
            row=pipe.transcribe(path,mode='full')
            return row['text'],row['selected_ids']
    elif name=='faster-whisper':
        from wmk.models import load_faster
        # Importing torch solely to synchronize would pollute the heap being tested.
        rt=ctypes.CDLL('libcudart.so.13')
        if rt.cudaSetDevice(0)!=0: raise RuntimeError('CUDA device 0')
        def sync():
            if rt.cudaDeviceSynchronize()!=0: raise RuntimeError('CUDA sync failed')
        fw=load_faster()
        metadata=dict(compute_type=fw.model.compute_type, version=importlib.metadata.version('faster-whisper'),
                      ctranslate2=importlib.metadata.version('ctranslate2'))
        def inference(path):
            gen,info=fw.transcribe(str(path),**dict(FASTER,suppress_tokens=[-1]))
            segments=list(gen)
            return ''.join(s.text for s in segments),[i for s in segments for i in s.tokens]
    else: raise ValueError(name)
    sync()
    emit(dict(mode=name,metadata=metadata,modules={x:x in sys.modules for x in ('torch','whisper','faster_whisper','ctranslate2')},
              gc_tracked_after_load=len(gc.get_objects())))
    for line in sys.stdin:
        path=Path(json.loads(line))
        sync()
        start=time.perf_counter_ns()
        text,ids=inference(path)
        sync()
        elapsed=(time.perf_counter_ns()-start)*1.e-6
        emit(dict(mode=name,text=text,ids=ids,latency_ms=elapsed))


def receive(proc,mode):
    line=proc.stdout.readline()
    if not line: raise RuntimeError(f'{mode} worker exited')
    row=json.loads(line)
    if row['mode']!=mode: raise RuntimeError('worker identity')
    return row


def operate(root,out,smoke):
    if out.exists(): raise FileExistsError(out)
    env=read_json(root/'environment.json')
    if env['role']!='development' or revision()!=env['revision']:
        raise ValueError('requires same verified PRO run')
    if read_json(root/'correctness.json')['status']!='PASS': raise ValueError('unqualified run')
    if smoke:
        from wmk.contract import clips
        cases=[next(clips('debug'))]
    else:
        cases=list(files())
    record=dict(device=env['device'],revision=env['revision'],binary_sha256=env['binary_sha256'],
                harness_sha256=sha(__file__),manifest_sha256=None if smoke else sha(HOLDOUT),
                purpose='post-hoc separate-process check',smoke=smoke,workers={},rows=[],status='INCOMPLETE')
    engines=('full','faster-whisper')
    children={}
    try:
        for mode in engines:
            proc=subprocess.Popen([sys.executable,str(Path(__file__).resolve()),'--worker',mode],
                                  stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,bufsize=1)
            children[mode]=proc
            info=record['workers'][mode]=receive(proc,mode)
            if mode=='full' and info['metadata']['binary_sha256']!=env['binary_sha256']:
                raise ValueError('changed extension')
            print(mode,info['modules'],info['gc_tracked_after_load'],flush=True)
        for index,(clip,path) in enumerate(cases):
            for rep in range(-1,1 if smoke else 5):
                for order,mode in enumerate(engines[::1 if (index+rep)%2==0 else -1]):
                    proc=children[mode]
                    proc.stdin.write(json.dumps(str(path))+'\n'); proc.stdin.flush()
                    row=receive(proc,mode)
                    if rep>=0:
                        record['rows'].append(dict(**row,clip_id=clip['id'],clip_sha256=clip['sha256'],rep=rep,order=order))
            write_json(out,record)
            print(clip['id'],'completed',flush=True)
    finally:
        for child in children.values():
            child.stdin.close()
        for child in children.values():
            try: child.wait(timeout=30)
            except subprocess.TimeoutExpired:
                child.kill();child.wait()
    if any(proc.returncode for proc in children.values()): raise RuntimeError('worker failed')
    record['status']='PASS'
    write_json(out,record)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--worker',choices=['full','faster-whisper'])
    ap.add_argument('--run',type=Path)
    ap.add_argument('--out',type=Path)
    ap.add_argument('--smoke',action='store_true')
    args=ap.parse_args()
    if args.worker: worker(args.worker)
    else: operate(args.run,args.out,args.smoke)
