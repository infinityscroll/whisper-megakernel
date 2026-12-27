"""Optional, checkpoint-free integration check using OpenAI's actual TextDecoder."""
import argparse
import importlib.metadata as md
import platform
from pathlib import Path

import numpy as np
import torch
import whisper
from whisper.model import ModelDimensions, Whisper, disable_sdpa
from whisper.decoding import DecodingTask
from wmk.contract import ROOT, MODELS, read_json, token_spec, write_json
from wmk.options import DECODE
from wmk.oracle import tiny, rounded
from wmk.replay import error


@torch.inference_mode()
def check(layers, heads, vocab, p):
    weights, own, cross, token = tiny(layers=layers,heads=heads,vocab=vocab,p=p)
    expected, kv, states = rounded(weights,own,cross,token,p,heads)
    model = Whisper(ModelDimensions(128,13,64,heads,1,vocab,48,64,heads,layers)).eval()
    missing,extra = model.decoder.load_state_dict({k:torch.from_numpy(v) for k,v in weights.items()},strict=False)
    assert not extra and len(missing)==3*layers and all('.cross_attn.' in k for k in missing)
    initial, seen = {}, []
    for i, block in enumerate(model.decoder.blocks):
        initial[block.attn.key] = torch.from_numpy(own[i,0,:p])[None]
        initial[block.attn.value] = torch.from_numpy(own[i,1,:p])[None]
        initial[block.cross_attn.key] = torch.from_numpy(cross[i,0])[None]
        initial[block.cross_attn.value] = torch.from_numpy(cross[i,1])[None]
        block.register_forward_hook(lambda module,inputs,out: seen.append(out[0,-1]))
    cache,hooks = model.install_kv_cache_hooks(initial)
    with disable_sdpa():
        raw = model.decoder(torch.tensor([[token]]),torch.zeros((1,13,64),dtype=torch.half),cache)[0,-1]
    for hook in hooks: hook.remove()
    got = torch.stack([cache[m][0,p] for b in model.decoder.blocks for m in (b.attn.key,b.attn.value)])
    stats = dict(kv=error(got.view(layers,2,64).numpy(),kv[:,:,p]), logits=error(raw.numpy(),expected),
                 hidden=error(torch.stack(seen).numpy(),states))
    for key,row in stats.items():
        assert row['max_abs']<=read_json(ROOT/'tests/tolerances.json')['toy'][key+'_max_abs']
    return dict(layers=layers,heads=heads,vocab=vocab,p=p,**stats)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    torch.set_num_threads(1)
    assert md.version('openai-whisper')==MODELS['openai']['version']
    model=Whisper(ModelDimensions(128,13,64,4,1,51866,448,64,4,1)).eval()
    task=DecodingTask(model,whisper.DecodingOptions(**DECODE))
    t=read_json(ROOT/'manifests/tokens.json')
    assert token_spec(task.tokenizer)==t and list(task._get_suppress_tokens())==t['always']
    assert task.sample_len==224 and list(task.initial_tokens)==t['prompt']
    for i in (0,1):
        raw=torch.arange(51866,dtype=torch.float32)[None]
        candidate=raw.clone()
        for f in task.logit_filters: f.apply(raw,torch.zeros((1,4+i),dtype=torch.long))
        candidate[0,t['always']+([] if i else t['first_only'])]=-torch.inf
        assert torch.equal(raw,candidate)
    rows=[check(*args) for args in [(1,4,131,4),(2,4,131,47),(2,1,51866,12)]]
    result=dict(device='CPU',platform=platform.machine(),python=platform.python_version(),torch=torch.__version__,
                whisper=md.version('openai-whisper'),token_contract=True,fixtures=rows)
    write_json(args.out,result)
    print(result)


if __name__=='__main__': main()
