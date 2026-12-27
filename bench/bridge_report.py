"""Keep stock file API, shared loader, CT2 generator, and bridge comparisons distinct."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import json

import numpy as np

from wmk.contract import ROOT, read_json, sha
from wmk.holdout import HOLDOUT
from .report import (bound, check_timing, paired_reduction, quality_difference, pairs,
                     table, corpus, firsts, literal, clip_medians)


def bridge_rows(run, expected, n):
    if run['status']!='PASS' or run['prompt']!=read_json(ROOT/'manifests/tokens.json')['prompt']:
        raise ValueError('direct native control mismatch')
    seen=set()
    samples=defaultdict(lambda:defaultdict(dict))
    for clip in run['clip_results']:
        cid=clip['clip_id']
        if cid in seen or clip['clip_sha256']!=expected[cid]['sha256']:
            raise ValueError('unverified or duplicate CT2 clip')
        seen.add(cid)
        if not clip.get('control_matches_stock',True): raise ValueError('generated control not comparable')
        for obs in clip['samples']:
            k=(obs['scope'],obs['engine'])
            if k[0] not in ('file','encoded') or k[1] not in ('bridge','ct2'):
                raise ValueError('unexpected diagnostic')
            if obs['engine']=='ct2' and obs['ids']!=clip['stock_ids']:
                raise ValueError('native output differs from stock')
            rep=obs['rep']
            if rep in samples[k][cid] or type(rep) is not int or not 0<=rep<n or not 0<obs['latency_ms']<float('inf'):
                raise ValueError('invalid pass')
            samples[k][cid][rep]=dict(latency_ms=obs['latency_ms'],normalized_text=obs['normalized'],
                                       normalized_reference=clip.get('normalized_reference',''),ids=obs['ids'])
    if seen!=set(expected) or len(samples)!=4: raise ValueError('missing clip or engine')
    for block in samples.values():
        if set(block)!=set(expected): raise ValueError('unpaired clips')
        for passes in block.values():
            if len(passes)!=n or len({tuple(r['ids']) for r in passes.values()})!=1:
                raise ValueError('missing passes or unstable direct decode')
    return samples


def aggregate(head, left, right):
    grouped=pairs(left,right)
    if len(grouped)!=len(left) or len(left)!=len(right): raise ValueError('incomplete pairing')
    x=[median(a['latency_ms'] for a,b in g) for g in grouped]
    y=[median(b['latency_ms'] for a,b in g) for g in grouped]
    reduction,interval=paired_reduction(x,y)
    text=f'{reduction:+.2%} [{interval[0]:+.2%}, {interval[1]:+.2%}]'
    e1,w1=corpus(list(firsts(left).values()))
    e2,w2=corpus(list(firsts(right).values()))
    if w1!=w2 or not w1: raise ValueError('reference length mismatch')
    return [head, f'{median(x):.2f}', f'{median(y):.2f}',f'{np.quantile(x,.95):.2f}',
            f'{np.quantile(y,.95):.2f}',text,f'{median(y)/median(x):.3f}×',sum(a<b for a,b in zip(x,y)),
            f'{e1}/{w1}',f'{e2}/{w2}']


def shared_input(folder,by_id,env):
    info=read_json(folder/'evidence.json')
    if (not bound(info,env) or info['status']!='PASS' or info['manifest_sha256']!=sha(HOLDOUT)
            or info['plan']!='pro-audio' or not info['matched']):
        raise ValueError('wrong same-loader run')
    result=defaultdict(lambda:defaultdict(dict))
    for line in (folder/'timings.jsonl').read_text().splitlines():
        row=json.loads(line)
        cid,mode,rep=row['clip_id'],row['mode'],row['rep']
        if (not bound(row,env) or not 0<=rep<5 or row.get('error') or mode not in ('full','faster-shared-audio')
                or row['clip_sha256']!=by_id[cid]['sha256'] or rep in result[mode][cid]):
            raise ValueError('unexpected same-loader pass')
        check_timing(row,by_id[cid])
        result[mode][cid][rep]=row
    for key in ('full','faster-shared-audio'):
        if set(result[key])!=set(by_id): raise ValueError('missing clip')
        for g in result[key].values():
            if len(g)!=5 or len({r['text'] for r in g.values()})!=1:
                raise ValueError('incomplete or unstable output')
    return result


def isolated_samples(root,held,env):
    raw=read_json(root/'isolation.json')
    if (not bound(raw,env) or raw['status']!='PASS' or raw['smoke'] or raw['manifest_sha256']!=sha(HOLDOUT)):
        raise ValueError('invalid separate interpreter data')
    rows=defaultdict(lambda:defaultdict(dict))
    official={}
    for line in (root/'pro-holdout-0/timings.jsonl').read_text().splitlines():
        r=json.loads(line)
        if r['rep']==0: official[r['mode'],r['clip_id']]=r
    for v in raw['rows']:
        name,cid,rep=v['mode'],v['clip_id'],v['rep']
        ref=official[name,cid]
        if (v['clip_sha256']!=held[cid]['sha256'] or rep in rows[name][cid] or rep not in range(5) or
            v['text']!=ref['text'] or v['ids']!=(ref['selected_ids'] or ref['output_ids']) or
                not 0<v['latency_ms']<float('inf')):
            raise ValueError('unpaired, changed or invalid independent-process output')
        rows[name][cid][rep]=dict(**v,normalized_reference=ref['normalized_reference'],normalized_text=ref['normalized_text'])
    if (set(rows)!={'full','faster-whisper'} or any(set(c)!=set(held) for c in rows.values())
            or any(len(g)!=5 for c in rows.values() for g in c.values())):
        raise ValueError('incomplete separate workers')
    if raw['harness_sha256']!=sha(ROOT/'bench/isolated.py'):
        raise ValueError('separate-interpreter harness hash mismatch')
    return rows


def isolation(root,held,env):
    if not (root/'isolation.json').exists(): return ['## Separate Python workers','Not run.']
    raw=read_json(root/'isolation.json')
    rows=isolated_samples(root,held,env)
    result=aggregate('Full vs stock',rows['full'],rows['faster-whisper'])
    modules=[[n,i['gc_tracked_after_load'],', '.join(k for k,v in i['modules'].items() if v)]
             for n,i in raw['workers'].items()]
    return ['## Post-hoc sensitivity: separate Python workers',
            'Added after the first repeat to check whether co-loading both packages in one Python process mattered. '
            'One long-lived worker per engine, one inference at a time on the same GPU, five paired file passes on each of the same 32 clips. '
            'Each worker synchronizes and times its own inference. The comparison uses stock file loading for faster-whisper, not shared PCM. '
            'Every returned text and token list matched the corresponding primary output. This does not isolate a particular garbage-collection call.',
            table(['Comparison','Full ms','Stock ms','Full p95','Stock p95','Reduction [95% CI]','Speedup','Wins','Full errors','Stock errors'],[result]),
            table(['Process','GC-tracked objects after loading','Relevant imports present'],modules)]


def report(root, trials):
    sections=['# Can replacing CT2 generation help faster-whisper?',
        'NVIDIA RTX PRO 6000 Blackwell Server Edition, large-v3, FP16, English, one file/request. '
        'This experiment does not patch CT2. It tests the public encoder boundary, not an internal plugin. '
        'See [interface and scope](transfer.md) and the [primary file pilot](pro-pilot.md).']
    if not (root/'bridge.json').exists(): return '\n\n'.join(sections+['Not run.'])+'\n'
    env=read_json(root/'environment.json')
    held={r['id']:r for r in read_json(HOLDOUT)['clips']}
    debug={r['id']:r for r in read_json(ROOT/'manifests/audio.json')['clips'] if r['split']=='debug'}
    raw=read_json(root/'bridge.json')
    if raw['manifest_sha256']!=sha(HOLDOUT) or not bound(raw,env): raise ValueError('wrong bridge evidence')
    measured=bridge_rows(raw,held,5)
    same=shared_input(root/'pro-audio-0',held,env)
    comparison=[]
    for scope in ('encoded','file'):
        comparison.append(aggregate('CT2 '+scope,measured[scope,'bridge'],measured[scope,'ct2']))
    comparison.append(aggregate('Shared loader',same['full'],same['faster-shared-audio']))
    sections+=['## Independent check, 32 speakers',
        'Five paired passes per clip after warmup, alternating order. Medians and p95 of per-clip medians, in ms. '
        'Positive reduction favors the candidate. 95% paired speaker bootstrap, 10,000 draws. Errors are normalized word edits / reference words.',
        table(['Comparison','Candidate','Control','Cand. p95','Ctrl. p95','Reduction [95% CI]','Speedup','Wins','Cand. errors','Ctrl. errors'],comparison),
        '- **CT2 encoded**: candidate OpenAI prompt + megakernel vs control CT2 `generate`, from the same resident CT2 features, through token selection and detokenization. This is not a cached-step timer.\n'
        '- **CT2 file**: add the same freshly loaded file, mel and CT2 encoder to both. The candidate is the hybrid. The control is the direct CT2 path, not `WhisperModel.transcribe`.\n'
        '- **Shared loader**: file through full text with the original OpenAI encoder + megakernel vs faster-whisper’s non-batched API, with the same freshly decoded array in both timers. Unlike the hybrid this uses each engine’s own encoder.',
        f"The native direct control reproduced stock token IDs on all clips. The hybrid matched the control’s IDs on {sum(r['same_ids'] for r in raw['clip_results'])}/32 clips; normalized text on {sum(r['same_normalized'] for r in raw['clip_results'])}/32. Both model implementations are resident; this is not a memory-saving integration.",
        'Hybrid − direct CT2, file: '+quality_difference(pairs(measured['file','bridge'],measured['file','ct2'])).replace('full − faster-whisper','bridge − native'),
        'Shared loader: '+quality_difference(pairs(same['full'],same['faster-shared-audio'])),
        '## Earlier debug measurements, not part of that estimate']
    rows=[]
    for label,file in [('Ordered V','bridge-initial.json'),('Fused probabilities','bridge-wave3.json'),('Local norm','bridge-private.json'),('Frozen rebuild','bridge-debug.json')]:
        record=read_json((trials if label!='Frozen rebuild' else root)/file)
        b=bridge_rows(record,debug,10)
        for cid in debug:
            vals=[median(r['latency_ms'] for r in b[scope,engine][cid].values()) for scope in ('encoded','file') for engine in ('ct2','bridge')]
            rows.append([label,cid,*[f'{n:.2f}' for n in vals]])
    sections.extend(['Two tuning clips. Ten alternating paired timed passes per clip / implementation. Separate processes and different binaries; compare within a row.',
        table(['Build','Clip','Native encoded ms','Bridge encoded ms','Native file ms','Bridge file ms'],rows)])
    sections.extend(isolation(root,held,env))
    return '\n\n'.join(sections)+'\n'


if __name__=='__main__':
    (ROOT/'docs/ct2.md').write_text(report(ROOT/'results/optimized',ROOT/'results/optimization'))
