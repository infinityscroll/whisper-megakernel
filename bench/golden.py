"""Manual-attention teacher, replay capture and independent calibration.

No custom decoder is called by calibration. The teacher-forced comparator runs
all text positions together, with precisely the same cross K/V as the singleton.
"""
import argparse
import math
from pathlib import Path
import numpy as np
import torch
from whisper.model import disable_sdpa

from wmk.contract import ROOT, SPEC, clips, read_json, sha, write_json
from wmk.environment import identity
from wmk.inference import Pipeline, cache_dict, items
from wmk.models import load_openai
from wmk.replay import Replays, error


def array(tensor):
    return tensor.detach().cpu().numpy().copy()


def native_rows(model, cache, p):
    return torch.stack([cache[m][0,p] for row in items(model) for m in row[:2]]).view(32,2,1280)


class Observe:
    def __init__(self, model):
        d = model.decoder
        self.hidden = [None] * len(d.blocks)
        self.handles = []
        self.dtypes = {k:str(v.dtype) for k,v in d.named_parameters() if not k.startswith('blocks.') or k.startswith('blocks.0.')}
        self.dtypes['mask'] = str(d.mask.dtype)
        for i, block in enumerate(d.blocks):
            self.handles.append(block.register_forward_hook(self._save(i)))
        for name, module in d.named_modules():
            if name in ('token_embedding','ln','blocks.0.attn_ln','blocks.0.attn.query',
                        'blocks.0.attn.key','blocks.0.cross_attn.value','blocks.0.mlp.0','blocks.0.mlp.1','blocks.0.mlp.2'):
                self.handles.append(module.register_forward_hook(self._dtype(name)))

    def _save(self, i):
        def save(module,args,out):
            self.hidden[i] = out[0,-1].clone()
        return save

    def _dtype(self,name):
        def record(module,args,out):
            self.dtypes[name+'.input'] = str(args[0].dtype)
            self.dtypes[name+'.output'] = str(out.dtype)
        return record

    def close(self):
        for handle in self.handles: handle.remove()


def capture(pipe, row, path, base, calibration):
    model = pipe.model
    prefix = list(pipe.ids['prompt'])
    forcing = pipe.tokenizer.encode(' ' + row['text'].lower())
    obs = Observe(model)
    req = pipe.prepare(path)
    store = Replays(base, row['id'])
    anchor = req.state.cross_kv.clone()
    info = dict(**identity(),clip_sha256=sha(path),clip_id=row['id'],split=row['split'],
                sdpa=False,prompt=prefix.copy(),positions=SPEC['positions'])
    store.start(info, features=array(req.features), cross=array(req.state.cross_kv))
    dtypes = obs.dtypes
    dtypes['features'] = str(req.features.dtype)
    dtypes['embedding_plus_position'] = str((model.decoder.token_embedding(req.token.zero_()) + model.decoder.positional_embedding[:1]).dtype)
    dtypes['tied_before_widen'] = str((model.decoder.token_embedding.weight[:1].half() @ model.decoder.token_embedding.weight[:2].half().T).dtype)
    dtypes['raw_logits'] = str(req.raw.dtype)
    dtypes['self_kv'] = str(req.state.self_kv.dtype)
    dtypes['cross_kv'] = str(req.state.cross_kv.dtype)
    dtypes['score_probe'] = str((req.features[:,:1,:64] @ req.features[:,:2,:64].transpose(-1,-2)).dtype)
    dtypes['mask_promotion_probe'] = str((req.features[:,:1,:64] + model.decoder.mask[:1,:1]).dtype)
    if (dtypes['embedding_plus_position'] != 'torch.float32' or dtypes['raw_logits'] != 'torch.float32'
            or dtypes['features'] != 'torch.float16' or dtypes['ln.weight'] != 'torch.float32'):
        raise RuntimeError(dtypes)
    forced = False
    saved = []
    trace = []
    try:
        token, margin = pipe.check_decision(req.raw, prefix)
        for p in range(4,448):
            if token == pipe.ids['eot'] or p >= 227:
                forced = True
            if forced:
                token = forcing[(p-4) % len(forcing)]
            prefix.append(token)
            req.token.fill_(token)
            save = p in SPEC['positions']
            if save:
                prior = array(torch.stack([req.cache[m][0] for pair in items(model) for m in pair[:2]]).view(32,2,p,1280))
            raw = model.decoder(req.token[None],req.features,kv_cache=req.cache)[0,0]
            selected, margin = pipe.check_decision(raw,prefix)
            trace.append(dict(p=p,input=token,selected=selected,margin=margin,forced=forced))
            if save:
                hidden = array(torch.stack(obs.hidden))
                kv = array(native_rows(model, req.cache,p))
                store.append(p,prefix=prefix,prior=prior,updated=kv,hidden=hidden,
                             raw=array(raw),selected=selected,margin=margin,forced=forced)
                saved.append((p,prefix.copy(),raw.clone(),hidden,kv))
            token = selected
    finally:
        req.close()
    if not torch.equal(anchor.view(torch.uint8), req.state.cross_kv.view(torch.uint8)):
        raise AssertionError('teacher mutated cross cache')
    write_json(store.path/'decisions.json',trace)
    report = dict(**info,dtypes=dtypes,index_sha256=sha(store.index),measurements=[])
    if calibration:
        # No incremental self KV. Cross KV is still reused; a zero-length self cache
        # makes the first offset zero, and installed hooks expose this pass's rows.
        for p,history,raw,hidden,kv in saved:
            inputs = torch.tensor([history],device='cuda',dtype=torch.long)
            empty = cache_dict(model,req.state.self_kv,req.state.cross_kv,0)
            cache, handles = model.install_kv_cache_hooks(empty)
            try:
                batch = model.decoder(inputs,req.features,kv_cache=cache)[0,-1]
                report['measurements'].append(dict(p=p,raw=error(array(batch),array(raw)),
                    hidden=error(array(torch.stack(obs.hidden)),hidden),
                    kv=error(array(native_rows(model,cache,p)),kv)))
            finally:
                for hook in handles: hook.remove()
    obs.close()
    return report


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, required=True)
    ap.add_argument('--calibrate', action='store_true')
    args = ap.parse_args()
    pipe = Pipeline(load_openai())
    with disable_sdpa():
        for row,path in clips('calibration' if args.calibrate else 'debug'):
            out = capture(pipe,row,path,args.run/'replays',args.calibrate)
            if args.calibrate:
                peak = max(m['raw']['max_abs'] for m in out['measurements'])
                out['suggested_logits_max_abs'] = max(4, math.floor(128 * peak) + 1) / 64
                write_json(args.run/'calibration.json',out)
                print('Independent manual reference comparisons:',out['measurements'],flush=True)
                print('Predeclared threshold:',out['suggested_logits_max_abs'])
            else:
                write_json(args.run/f"golden-{row['id']}.json",out)
                print('Captured',row['id'],out['index_sha256'],flush=True)


if __name__=='__main__': main()
