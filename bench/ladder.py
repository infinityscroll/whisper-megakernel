"""Compare same-order Blackwell schedules on debug replays, never the holdout."""
import argparse
import copy
import re
from pathlib import Path
from statistics import median

import torch

from .trials import extension
from .verify import begin, checked, identical
from wmk.contract import ROOT, SPEC, clips, read_json, revision, write_json
from wmk.inference import Pipeline
from wmk.models import load_openai
from wmk.replay import Replays, compare
from wmk.runtime import LARGE, State, Workspace, pack, step


PHASES = ['self_norm', 'self_qkv', 'self_score', 'self_softmax', 'self_values', 'self_out',
          'cross_norm', 'cross_query', 'cross_score', 'cross_softmax', 'cross_values', 'cross_out',
          'mlp_norm', 'mlp_up_gelu', 'mlp_down']


def phase_cycles(cycles):
    """CTA 0 local clock, not synchronized timestamps between SMs."""
    deltas = cycles.diff().tolist()
    if len(deltas) != 32*15+3 or min(deltas) <= 0:
        raise ValueError('missing or unordered clock stamps')
    return {'embed':deltas[0], 'last_norm':deltas[-2], 'score_vocab':deltas[-1],
            **{name:sum(deltas[1+i:-2:15]) for i,name in enumerate(PHASES)}}


def version_info(name):
    if not re.fullmatch('[a-z0-9-]+',name): raise ValueError(name)
    plan,digest = extension(name)
    return plan,dict(binary_sha256=digest,attributes=plan.attributes(),checks=[])


@torch.inference_mode()
def run(args):
    gates = read_json(ROOT/'tests/tolerances.json')['real']
    if args.out.exists(): raise FileExistsError(args.out)
    pipe = Pipeline(load_openai())
    initial=pipe.weights.plan.attributes()
    packed = {(initial['striped'],initial.get('paired_down',False)):pipe.weights.params}
    weights, desc = {}, {}
    for name in args.builds:
        w = copy.copy(pipe.weights)
        w.plan, version = version_info(name)
        attrs = version['attributes']
        w.values8=attrs.get('values8',False)
        w.keys4=attrs.get('keys4',False)
        layout=(attrs['striped'],attrs.get('paired_down',False))
        if layout not in packed:
            packed[layout] = pack(pipe.model.decoder.state_dict(), LARGE, *layout)
        w.params = packed[layout]
        if attrs['clock_probe']:
            w.params += (torch.empty(LARGE.layers*15+4,dtype=torch.long,device='cuda'),)
        desc[name], weights[name] = version, w
    timed = [n for n in args.builds if not desc[n]['attributes']['clock_probe']]
    probes = [n for n in args.builds if n not in timed]
    if not timed or len(weights)!=len(args.builds): raise ValueError('need a unique uninstrumented control')
    result = dict(device=torch.cuda.get_device_name(), revision=revision(), builds=desc,
                  control=timed[0], timings=[], cycles=[], status='INCOMPLETE')
    start,end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for idx, (clip,_) in enumerate(clips('debug')):
        store=Replays(args.run/'replays',clip['id'])
        cross=torch.as_tensor(store.read('common')['cross'],device='cuda')
        snapshot=cross.clone()
        for pos in SPEC['positions']:
            meta=dict(clip_id=clip['id'],p=pos)
            ref=store.read(pos)
            meta['forced']=bool(ref['forced'])
            token=torch.tensor([int(ref['prefix'][-1])],device='cuda')
            prior=torch.as_tensor(ref['prior'],device='cuda')
            reference=None
            for name in [*timed,*probes]:
                pipe.weights=weights[name]
                request=begin(pipe,prior,cross,pos,True)
                got=checked(pipe,'full',request,ref['prefix'].tolist(),pos,snapshot)
                request[0].position=pos
                control=checked(pipe,'layerwise',request,ref['prefix'].tolist(),pos,snapshot)
                identical(got,control,['raw','hidden','updated'])
                if reference is None: reference=got
                stats=compare(got,ref,gates)
                row=dict(**meta,raw=stats['raw'],kv_max=stats['updated']['max_abs'],
                         hidden_max=stats['hidden']['max_abs'],failed=stats['failed'])
                desc[name]['checks'].append(row)
                try:
                    identical(got,reference,['raw','hidden','updated'])
                    row['same_bits']=True
                    if stats['failed']: raise AssertionError(stats['failed'])
                except AssertionError as exc:
                    row['mismatch']=str(exc)
                    result['status']='FAIL'
                    write_json(args.out,result)
                    raise
            # All inferences use a common frozen prefix. Only row p is overwritten.
            # No prefill or adjacent benchmark work between the two event timestamps.
            own=begin(pipe,prior,cross,pos)[0].self_kv
            scratch=Workspace.allocate()
            logits=torch.empty(LARGE.vocab,device='cuda')
            states={name:State(w,own,cross,pos) for name,w in weights.items()}
            for name in probes:
                for rep in range(-2,5):
                    req=states[name]; req.position=pos
                    step(token,pos,req,scratch,logits)
                    cycles=phase_cycles(req.weights.params[-1])
                    if rep>=0:
                        result['cycles'].append(dict(**meta,build=name,rep=rep,cycles=cycles))
            for trial in range(2):
                samples={name:[] for name in timed}
                for rep in range(-2,5):
                    offset=(pos+trial+idx+rep)%len(timed)
                    for order,name in enumerate(timed[offset:]+timed[:offset]):
                        req=states[name]; req.position=pos
                        start.record()
                        step(token,pos,req,scratch,logits)
                        end.record(); end.synchronize()
                        if rep>=0:
                            us=start.elapsed_time(end)*1000
                            samples[name].append(us)
                            result['timings'].append(dict(**meta,build=name,rep=rep,trial=trial,order=order,us=us))
                print(clip['id'],pos,trial,{n:round(median(v),1) for n,v in samples.items()},flush=True)
            write_json(args.out,result)
    result['status']='PASS'
    write_json(args.out,result)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',required=True,type=Path)
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('builds',nargs='+')
    run(ap.parse_args())
