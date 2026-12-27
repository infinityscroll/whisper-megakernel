"""Copy-free streaming read probe, separate from decoder measurements."""
import argparse
from pathlib import Path
from statistics import median
import torch
from wmk.environment import configure, identity
from wmk.runtime import Weights, LARGE
from wmk.contract import write_json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True)
    args = ap.parse_args()
    configure()
    plan = Weights.plan_for(LARGE)
    attr = plan.attributes()
    n = 1<<28
    assert n*4 > attr['l2_bytes']
    # Non-constant data avoids a probe of compressible, zero-filled memory.
    torch.manual_seed(20250625)
    src = torch.rand(n,device='cuda',dtype=torch.float32)
    dst = torch.empty(attr['grid'] * 16 * (attr['threads']//32),device='cuda',dtype=torch.float32)
    samples=[]
    for rep in range(-3,15):
        a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        a.record(); plan.probe(src,dst); b.record(); b.synchronize()
        if rep>=0: samples.append(a.elapsed_time(b))
    if not torch.isclose(src.sum(),dst.sum(),rtol=1e-5):
        raise ValueError('read checksum')
    row = dict(**identity(),read_bytes=n*4,write_bytes=dst.numel()*4, l2_bytes=attr['l2_bytes'],
               ms=samples,bandwidth_gbs=n*4/median(samples)/1e6)
    write_json(args.out,row)
    print(row)


if __name__=='__main__': main()
