"""Independent singleton, stateful chain and free-running release checks."""
import argparse
from pathlib import Path

import numpy as np
import torch
from whisper.model import disable_sdpa

from wmk.contract import ROOT, SPEC, clips, read_json, sha, write_json
from wmk.environment import identity
from wmk.inference import Pipeline, cache_dict
from wmk.models import load_openai
from wmk.replay import Replays, compare
from wmk.runtime import State, Workspace, step, _control, pack_values
from .golden import Observe, array, native_rows


def device(a):
    return torch.as_tensor(a,device='cuda')


def same(a,b):
    return torch.equal(a.view(torch.uint8),b.view(torch.uint8))


def begin(pipe, prior, cross, p, capture=False):
    s = pipe.weights.shape
    base = torch.full((s.layers*2*s.capacity*s.width+128,),-17.,device='cuda',dtype=torch.half)
    own = base[64:-64].view(s.layers,2,s.capacity,s.width)
    own[:,:,:p].copy_(prior)
    out = torch.full((s.vocab+128,),-17.,device='cuda')
    ws = Workspace.allocate(s,capture)
    return State(pipe.weights,own,cross,p), ws, out[64:-64], (base[:64],base[-64:],out[:64],out[-64:])


def checked(pipe, mode, req, prefix, p, cross_snapshot):
    state, ws, logits, guards = req
    old = state.self_kv.clone()
    token = torch.tensor([prefix[-1]],device='cuda',dtype=torch.long)
    (step if mode == 'full' else _control)(token,p,state,ws,logits)
    if state.position != p+1 or not same(state.self_kv[:,:,:p],old[:,:,:p]) or not same(state.self_kv[:,:,p+1:],old[:,:,p+1:]):
        raise AssertionError(f'{mode} cache corruption p={p}')
    if state.weights.values8 and not same(state.native_cross,pack_values(cross_snapshot,state.weights.keys4)):
        raise AssertionError('modified packed cross cache')
    if not same(state.cross_kv,cross_snapshot) or any(not bool((g == -17.).all()) for g in guards):
        raise AssertionError('modified cross cache or out-of-bounds write')
    if not same(logits,logits.half().float()) or not torch.isfinite(logits).all():
        raise AssertionError('nonfinite or unrounded logits')
    selected,margin = pipe.check_decision(logits,prefix)
    return dict(raw=array(logits),updated=array(state.self_kv[:,:,p]),selected=selected,
                margin=margin,hidden=array(ws.capture) if ws.capture is not None else None)


def identical(x,y,keys):
    for k in keys:
        if x[k].tobytes() != y[k].tobytes():
            mismatch = np.argwhere(x[k]!=y[k])
            raise AssertionError(f'{k} mismatch, first index: {mismatch[:1]}')


def verify_one(pipe,store,gates):
    common = store.read('common')
    cross = device(common['cross'])
    snapshot = cross.clone()
    evidence = []
    for p in SPEC['positions']:
        ref = store.read(p)
        prior = device(ref['prior'])
        baseline = None
        for mode in ('full','layerwise'):
            req = begin(pipe,prior,cross,p,True)
            got = checked(pipe,mode,req,ref['prefix'].tolist(),p,snapshot)
            measured = compare(got,ref,gates)
            release = begin(pipe,prior,cross,p,False)
            repeat = checked(pipe,mode,release,ref['prefix'].tolist(),p,snapshot)
            identical(got,repeat,['updated','raw'])
            if baseline: identical(got,baseline,['updated','hidden','raw'])
            baseline = got
            evidence.append(dict(kind='identical',mode=mode,p=p,forced=bool(ref['forced']),**measured))
            if p == 447:
                try:
                    step(torch.zeros(1,device='cuda',dtype=torch.long),448,*release[:3])
                except ValueError:
                    pass
                else:
                    raise AssertionError('accepted p=448')
    # Fixed chain, *not* restoring teacher KV between steps. The inputs are taken
    # from the saved transcript (forced continuation if the teacher has stopped).
    inputs = read_json(store.path/'decisions.json')[:SPEC['chain_steps']]
    prior = device(store.read(4)['prior'])
    features = device(common['features'])
    reqs = {mode:begin(pipe,prior,cross,4,True) for mode in ('full','layerwise')}
    release = {mode:begin(pipe,prior,cross,4,False) for mode in reqs}
    cache, hooks = pipe.model.install_kv_cache_hooks(cache_dict(pipe.model,prior,cross,4))
    obs = Observe(pipe.model)
    history = pipe.ids['prompt'].copy()
    try:
        for i,row in enumerate(inputs):
            p = 4+i
            history.append(row['input'])
            raw = pipe.model.decoder(torch.tensor([[row['input']]],device='cuda'),features,kv_cache=cache)[0,0]
            token,margin = pipe.check_decision(raw,history)
            ref = dict(raw=array(raw), updated=array(native_rows(pipe.model,cache,p)),
                       hidden=array(torch.stack(obs.hidden)),selected=token,margin=margin)
            baseline = None
            for mode in reqs:
                got = checked(pipe,mode,reqs[mode],history,p,snapshot)
                repeat = checked(pipe,mode,release[mode],history,p,snapshot)
                identical(got,repeat,['updated','raw'])
                if baseline: identical(got,baseline,['updated','hidden','raw'])
                baseline = got
                evidence.append(dict(kind='chain',mode=mode,p=p,forced=row['forced'],
                                     **compare(got,ref,gates)))
    finally:
        obs.close()
        for hook in hooks: hook.remove()
    return evidence


def first_difference(a,b):
    for i in range(max(len(a),len(b))):
        if a[i:i+1] != b[i:i+1]: return i
    return None


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    args = ap.parse_args()
    gates = read_json(ROOT/'tests/tolerances.json')['real']
    if gates['logits_max_abs'] is None: raise RuntimeError('freeze independent calibration before verification')
    pipe = Pipeline(load_openai())
    out = dict(**identity(),release_recheck=True,bitwise_partition_match=True,
               gates=gates,clips={},status='FAIL',failures=[])
    target = args.run/'correctness.json'
    for row,path in clips('debug','edge'):
        key = row['id']
        block = out['clips'][key] = dict(audio=[],replay=[])
        if row['split']=='debug':
            store = Replays(args.run/'replays',key)
            meta = read_json(store.index)['source']
            if meta['clip_sha256'] != sha(path) or meta['sdpa'] is not False:
                raise ValueError('unexpected oracle')
            with disable_sdpa():
                block['replay'] = verify_one(pipe,store,gates)
            for r in block['replay']:
                if r['failed']:
                    out['failures'].append([key,r['mode'],r['kind'],r['p'],r['failed']])
        for manual in (True,False):
            ref = pipe._run(path,'reference',manual=manual,audit=True)
            results = [ref]
            for mode in ('full','layerwise'):
                trial = pipe._run(path,mode,manual=manual,audit=True)
                idx = first_difference(ref['selected_ids'],trial['selected_ids'])
                trial['first_difference'] = idx
                if idx is not None:
                    trial['reference_margin'] = ref['margins'][idx] if idx < len(ref['margins']) else None
                    if row['split']=='debug':
                        out['failures'].append([key,mode,'greedy',idx,manual])
                results.append(trial)
            if results[1]['selected_ids'] != results[2]['selected_ids']:
                raise AssertionError('partition changed greedy result')
            block['audio'].extend(results)
        print(key,'first failures:',out['failures'][:2],flush=True)
        write_json(target,out)
    out['status'] = 'FAIL' if out['failures'] else 'PASS'
    write_json(target,out)
    if out['failures']: raise SystemExit(f"{len(out['failures'])} failed gates, see {target}")


if __name__=='__main__': main()
