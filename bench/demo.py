"""Real transcription CLI, plus isolated profiler probes for the trace verifier."""
import argparse
import json
from pathlib import Path
import torch
from wmk.contract import clips, sha, write_json
from wmk.environment import configure, identity, run
from wmk.inference import Pipeline, mark
from wmk.models import load_openai
from wmk.runtime import Shape, State, Weights, Workspace, step


def fixture(extra):
    from wmk.oracle import tiny
    w, own, cross, _ = tiny(layers=32)
    s = Shape(32,64,4,48,13,131)
    params = Weights({k: torch.tensor(a,device='cuda') for k,a in w.items()},s)
    ws = Workspace.allocate(s)
    mask = torch.tensor([1],device='cuda')
    def execute():
        with mark('prefill',True):
            a,b = [torch.tensor(v,device='cuda') for v in (own,cross)]
            req = State(params,a,b)
            token = torch.empty(1,device='cuda',dtype=torch.long)
            raw = torch.arange(s.vocab,device='cuda',dtype=torch.float32)
            scores = torch.empty_like(raw)
        # Exercise exactly the same submissions as the measured loop. IDs in this
        # scheduling probe are synthetic: an oracle/token proof requires real audio.
        for i in range(3):
            with mark(f'filter:{i}',True):
                scores.copy_(raw)
                scores.index_fill_(0,mask,-torch.inf)
                if not i: scores.index_fill_(0,mask,-torch.inf)
            with mark(f'select:{i}',True):
                torch.argmax(scores,dim=0,keepdim=True,out=token)
                token.item()
            if i < 2:
                with mark(f'decoder_step:{i}',True):
                    step(token,i+4,req,ws,raw,trace=True)
                    if extra:
                        req.position -= 1
                        step(token,i+4,req,ws,raw,trace=True)
        return dict(mode='full',input_ids=[3,4],selected_ids=[3,4,50257],positions=[4,5],
                    stop_reason='eot',synthetic=True)
    return execute


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode',choices=['reference','full','layerwise'],default='full')
    ap.add_argument('--audio',type=Path)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--profile',action='store_true')
    ap.add_argument('--audit',type=Path)
    ap.add_argument('--probe',choices=['positive','negative'])
    args = ap.parse_args()
    if (args.mode=='layerwise' or args.probe) and not args.profile:
        ap.error('control/probe modes require --profile')
    if args.out.exists(): ap.error('refusing to replace demo log')
    configure()
    if args.probe:
        execute = fixture(args.probe=='negative')
        digest = sha(__file__)
    else:
        path = args.audio or next(clips('debug'))[1]
        digest = sha(path)
        p = Pipeline(load_openai())
        execute = lambda: p._run(path,args.mode,trace=args.profile)
        if args.profile:
            p._run(path,args.mode)
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.start()
    try:
        row = execute()
        torch.cuda.synchronize()
    finally:
        if args.profile: torch.cuda.profiler.stop()
    row.update(**identity(),clip_sha256=digest,nsys_version=run('nsys','--version'))
    if args.audit: row['prefill_audit']=json.loads(args.audit.read_text())
    write_json(args.out,row)
    print(row)


if __name__ == '__main__': main()
