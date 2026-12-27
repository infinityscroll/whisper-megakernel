"""Development-only paired trials. No changes to which binary is used for release."""
import argparse
import copy
import importlib.util
from pathlib import Path
from statistics import median

import torch
from wmk.contract import ROOT, SPEC, read_json, write_json, revision, sha, clips
from wmk.models import load_openai
from wmk.environment import require_device
from wmk.inference import Pipeline
from wmk.replay import Replays, compare
from wmk.runtime import State, Workspace, step, LARGE, pack
from .verify import begin, checked, identical


NAMES=('base','tile16','block128','w128','w256')


def extension(name):
    directory=ROOT/'.build'/('trial-'+name)
    so,=directory.glob('_wmk*.so')
    # An alias to the in-process release must use its existing pybind types.
    import _wmk
    if so.samefile(_wmk.__file__):
        return _wmk.Plan(*LARGE),sha(so)
    spec=importlib.util.spec_from_file_location(name+'._wmk',so)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Plan(*LARGE),sha(so)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    require_device()
    if args.out.exists(): raise FileExistsError(args.out)
    pipe=Pipeline(load_openai())
    gates=read_json(ROOT/'tests/tolerances.json')['real']
    params, desc={},{}
    original=pack(pipe.model.decoder.state_dict(),LARGE,False)
    for name in NAMES:
        w=copy.copy(pipe.weights)
        w.params=original
        w.values8=False
        w.plan,digest=extension(name)
        params[name]=w
        desc[name]=dict(binary_sha256=digest,attributes=w.plan.attributes(),checks=[])
    rows=[]
    data=dict(device=torch.cuda.get_device_name(),revision=revision(),builds=desc,timings=rows)
    for index,(clip,_) in enumerate(clips('debug')):
        store=Replays(args.run/'replays',clip['id'])
        cross=torch.as_tensor(store.read('common')['cross'],device='cuda')
        snapshot=cross.clone()
        for pos in SPEC['positions']:
            ref=store.read(pos)
            prior=torch.as_tensor(ref['prior'],device='cuda')
            token=torch.tensor([int(ref['prefix'][-1])],device='cuda')
            fixtures={}
            for name in NAMES:
                pipe.weights=params[name]
                req=begin(pipe,prior,cross,pos,True)
                a=checked(pipe,'full',req,ref['prefix'].tolist(),pos,snapshot)
                req[0].position=pos
                b=checked(pipe,'layerwise',req,ref['prefix'].tolist(),pos,snapshot)
                identical(a,b,['raw','updated','hidden'])
                stats=compare(a,ref,gates)
                desc[name]['checks'].append(dict(clip_id=clip['id'],p=pos,raw=stats['raw'],
                    kv=stats['updated']['max_abs'],hidden=stats['hidden']['max_abs'],failed=stats['failed']))
                if stats['failed']:
                    write_json(args.out,data)
                    raise RuntimeError((name,clip['id'],pos,stats['failed']))
                fixtures[name]=begin(pipe,prior,cross,pos,False)[:3]
            # One step per event pair; rotate variants within each fixture.
            # Repeating p only overwrites the new row. The prior rows are frozen.
            start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for trial in range(2):
                for rep in range(-1,5):
                    offset=(index+pos+trial+rep)%len(NAMES)
                    for name in NAMES[offset:]+NAMES[:offset]:
                        state,ws,logits=fixtures[name]
                        state.position=pos
                        start.record(); step(token,pos,state,ws,logits); end.record()
                        end.synchronize()
                        if rep>=0:
                            rows.append(dict(clip_id=clip['id'],p=pos,forced=bool(ref['forced']),
                                             trial=trial,rep=rep,build=name,us=1000*start.elapsed_time(end)))
            for k in range(2):
                print(clip['id'],pos,k,{n:round(median(r['us'] for r in rows if r['clip_id']==clip['id']
                    and r['p']==pos and r['trial']==k and r['build']==n)) for n in NAMES},flush=True)
            write_json(args.out,data)
    # The same misaligned tied matrix must take the narrow fallback without a tail overread.
    for name in ('w128','w256'):
        w=copy.copy(params[name]); tied=w.params[-1]
        pad=torch.empty(tied.numel()+2,dtype=tied.dtype,device=tied.device)
        offset=pad[2:].view_as(tied).copy_(tied)
        assert offset.data_ptr()%32==4
        w.params=(*w.params[:-1],offset)
        pipe.weights=w
        req=begin(pipe,prior,cross,pos,True)
        got=checked(pipe,'full',req,ref['prefix'].tolist(),pos,snapshot)
        assert not compare(got,ref,gates)['failed']
        desc[name]['offset_tied_pass']=True
    data['status']='PASS'
    write_json(args.out,data)


if __name__=='__main__': main()
