"""CPU analysis of the second development round's paired build trials."""
from collections import defaultdict
from statistics import median
import argparse
from pathlib import Path

from .report import table
from wmk.contract import ROOT, SPEC, read_json


def summarize(data):
    if data.get('status') != 'PASS':
        raise ValueError('failed or unfinished runs are not eligible')
    grouped = defaultdict(dict)
    for r in data['timings']:
        key = (r['build'],r['trial'],r['clip_id'],r['p'])
        if r['rep'] in grouped[key] or not 0 < r['us'] < float('inf'):
            raise ValueError('invalid paired timings')
        grouped[key][r['rep']] = r['us']
    names = [n for n,d in data['builds'].items() if not d['attributes']['clock_probe']]
    clips = sorted({r['clip_id'] for r in data['timings']})
    if len(clips)!=2 or len(grouped)!=len(names)*16:
        raise ValueError('need 2 clips × 4 positions × 2 repeats per build')
    def time(name,trial,clip,p):
        values=grouped[name,trial,clip,p]
        if set(values) != set(range(5)): raise ValueError('incomplete repetitions')
        return median(values.values())
    scores = {}
    for name in names:
        checks=data['builds'][name]['checks']
        if len(checks)!=8 or not all(c['same_bits'] and not c['failed'] for c in checks):
            raise ValueError('incomplete or failed bit checks')
        for trial in range(2):
            scores[name,trial] = [median(time(name,trial,c,p) for c in clips) for p in SPEC['positions']]
    return names,scores


def reduce_times(parent,current):
    gains=[1-b/a for a,b in zip(parent,current,strict=True)]
    return median(gains),min(gains)


def overview(data,pairs=None):
    names,scores=summarize(data)
    if pairs is None:
        pairs={name:data['control'] for name in names}
    rows=[]
    for name in names:
        attrs=data['builds'][name]['attributes']
        parent=pairs.get(name,data['control'])
        for trial in range(2):
            values=scores[name,trial]
            gain,worst=reduce_times(scores[parent,trial],values)
            rows.append([name,parent,trial+1,attrs['registers_per_thread'],attrs['active_per_sm'],
                         *(f'{x:.1f}' for x in values), f'{gain:+.2%}',f'{worst:+.2%}'])
    sections=[table(['Build','vs','Round','Regs','CTAs/SM capacity',*[f'p={p} µs' for p in SPEC['positions']],
                     'Median reduction','Worst reduction'],rows)]
    if data['cycles']:
        records=defaultdict(list)
        for obs in data['cycles']:
            total=sum(obs['cycles'].values())
            for k,v in obs['cycles'].items(): records[obs['build'],k,obs['p']].append(100*v/total)
        sections.append('**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. '
                        'CTA 0 only; timestamps on a separate instrumented binary include synchronization. '
                        'The final vocabulary stamp is before the kernel drains. These are not timings.')
        phases=sorted({(n,k) for n,k,p in records},key=lambda nk: -median(records[nk[0],nk[1],32]))
        sections.append(table(['Build','Phase',*[f'p={p}' for p in SPEC['positions']]],
                              [[n,k,*(f'{median(records[n,k,p]):.2f}' for p in SPEC['positions'])] for n,k in phases]))
    return '\n\n'.join(sections)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('file',type=Path)
    ap.add_argument('--parent',nargs='*',default=[])
    args=ap.parse_args()
    print(overview(read_json(args.file),dict(x.split(':') for x in args.parent)))
