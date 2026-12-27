"""One pre-restored decoder step for Nsight Compute. Never a timer or launch proof."""
import argparse
from pathlib import Path
import torch
from wmk.contract import clips
from wmk.environment import identity
from wmk.models import load_openai
from wmk.replay import Replays
from wmk.runtime import State, Weights, Workspace, step


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args()
    model=load_openai()
    weights=Weights(model.decoder.state_dict())
    clip,_=list(clips('debug'))[1]
    store=Replays(args.run/'replays',clip['id'])
    pos=32
    sample=store.read(pos)
    cross=torch.as_tensor(store.read('common')['cross'],device='cuda')
    own=torch.empty((32,2,448,1280),device='cuda',dtype=torch.half)
    own[:,:,:pos].copy_(torch.from_numpy(sample['prior']))
    token=torch.tensor([int(sample['prefix'][-1])],device='cuda')
    ws=Workspace.allocate()
    logits=torch.empty(51866,device='cuda')
    # Repeating p overwrites only the same row, not part of the prior prefix.
    for _ in range(5): step(token,pos,State(weights,own,cross,pos),ws,logits)
    torch.cuda.synchronize()
    print(dict(**identity(),clip_id=clip['id'],position=pos,forced=bool(sample['forced'])),flush=True)
    torch.cuda.profiler.start()
    step(token,pos,State(weights,own,cross,pos),ws,logits)
    torch.cuda.synchronize()
    torch.cuda.profiler.stop()
    if not torch.isfinite(logits).all(): raise RuntimeError('non-finite')


if __name__=='__main__': main()
