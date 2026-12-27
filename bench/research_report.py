"""Generate the decision trail from unprofiled arithmetically checked replays."""
from pathlib import Path
from statistics import median

from wmk.contract import ROOT, read_json
from .compare_schedules import overview
from .report import table


def decision_report(root):
    stages = [
        ('screen','Normalization, loop unrolling and first packing attempt',{'striped':'unroll'}),
        ('cache','Short unroll, shared queries and cache hints',{'bypass':'packed'}),
        ('temporal','Lossless V packets and residency',{'dual':'keys','value8':'dual'}),
        ('residency','Combine packet layout and grid occupancy',{'resident':'value8','packet':'resident'}),
        ('locality','Fuse probability production into V consumers',{'probs':'resident','preload':'resident','triple':'resident'}),
        ('issue','Input vector stores, V work distribution and a third wave',{'wave3':'probs','vectors':'probs','spread':'probs'}),
        ('down','Paired warps for a 5120-wide down projection',{'paired':'wave3'}),
        ('barriers','Remaining synchronization bottlenecks',{'early':'paired','private':'early','self':'paired'}),
    ]
    d=['# Ordered schedule trials on NVIDIA RTX PRO 6000 Blackwell',
       'Two dev-clean clips, two paired rounds of five timed events per build and position, after two warmups. Cells are medians of two clip medians. Time covers a whole cached `full` step, no restoration; p=32 is forced on one clip, p=128 and 447 on both. Reduction columns are the median and minimum of four signed position reductions vs the indicated control. Every candidate in a table matched the original raw logit, hidden and updated KV bits on all eight singleton states and matched its own layerwise control. The independent 32-speaker set is **not** used here.',
       'Each block of trials has a separate revision. Parent comparisons are **within** a block. Capacity means the maximum reported by the occupancy API, not the requested number of CTAs per SM. Clock runs have their own binary hashes, are excluded from all timing tables, and can perturb the instruction schedule. The final evidence requires fresh noninstrumented runs.']
    for stem,label,parents in stages:
        file=root/(stem+'.json')
        d.append('## '+label)
        if not file.exists(): d.append('Not run.'); continue
        raw=read_json(file)
        d.append(f"`{raw['revision'][:10]}` · [raw results](../results/optimization/{stem}.json)")
        d.append(overview(raw,parents))
    return '\n\n'.join(d)+'\n'


if __name__=='__main__':
    (ROOT/'docs/schedule-trials.md').write_text(decision_report(ROOT/'results/optimization'))
