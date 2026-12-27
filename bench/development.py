"""Generate a diagnostic-only report from a PRO 6000 run; never score the stretch goal."""
import argparse
from pathlib import Path
from statistics import median

import numpy as np

from wmk.contract import ROOT, read_json, role
from .report import (table, clip_medians, compare, corpus, firsts, pairs, passes,
                     phase_breakdown, read_samples, speed_budget, fusion_comparison,
                     signature, launch_summary, mode_metrics, replay_checks, bound,
                     MODES, WRAPPER, POSITIONS, HIDDEN)


def dev_report(root):
    title = '# Development experiment: Whisper large-v3 on RTX PRO 6000 Blackwell'
    if not (root/'fusion/evidence.json').exists():
        return title + '\n\nDevelopment comparison: not run. No RTX 5090 result.\n'
    clips = {r['id']:r for r in read_json(ROOT/'manifests/audio.json')['clips'] if r['split']=='debug'}
    e = read_json(root/'fusion/evidence.json')
    if role(e['device'],e['compute_capability'],e['visible_gpus'])!='development':
        raise ValueError('not the development GPU')
    controls = read_json(root/'controls/evidence.json')
    valid = read_json(root/'correctness.json')
    traces = {m:read_json(root/f'trace-{m}.json') for m in WRAPPER}
    proof = {m:launch_summary(t,m,e,{v['sha256'] for v in clips.values()}) for m,t in traces.items()}
    for r in (controls, valid, e):
        if not bound(r,e) or r['status']!='PASS': raise ValueError('run failed or incompatible evidence')
    f,fail_a = read_samples(root/'fusion/timings.jsonl',clips)
    ext,fail_b = read_samples(root/'controls/timings.jsonl',clips)
    replay,fail_c = read_samples(root/'fusion/replay.jsonl',clips,replay=True)
    issues,labels = replay_checks(replay,clips,e)
    if issues or fail_a or fail_b or fail_c or not all(ok for label,ok in proof.values()):
        raise ValueError([issues,fail_a,fail_b,fail_c,proof])
    timing = {m:(f if m in WRAPPER else ext)[m,'debug'] for m in MODES}
    for sample in [*timing.values(),ext['reference','debug']]:
        if len(passes(sample))!=len(clips)*5 or any(not bound(r,e) for r in passes(sample)):
            raise ValueError('incomplete or mixed-revision development passes')
    for g in pairs(timing['full'],timing['layerwise']):
        if any(signature(a)!=signature(b) for a,b in g): raise ValueError('partition disagreement')
    rows,per_clip,details = [],[],[]
    for mode,sample in timing.items():
        replay_us=[f"{median(clip_medians(replay[mode,p],'us')):,.1f}" if mode in WRAPPER else HIDDEN for p in POSITIONS]
        lat=clip_medians(sample,'latency_ms')
        errors,words=corpus(list(firsts(sample).values()))
        status=(e if mode in WRAPPER else controls)['validation'][mode]
        rows.append([mode,proof.get(mode,(HIDDEN,False))[0],*replay_us,f'{median(lat):.2f}',
                     f'{np.quantile(lat,.95):.2f}',f'{errors}/{words} ({errors/words:.2%})',status])
        details.append([mode,*mode_metrics(sample,len(clips))])
        for cid,parts in sample.items():
            per_clip.append([cid,mode,f"{median(r['latency_ms'] for r in parts.values()):.2f}",
                             str(parts[0]['tokens']),parts[0].get('stop_reason') or HIDDEN,
                             str(len({signature(r) for r in parts.values()}))])
    errors=[]
    for kind in ['identical','chain']:
        records=[z for clip in valid['clips'].values() for z in clip['replay'] if z['kind']==kind and z['mode']=='full']
        if len(records)!=len(clips)*(4 if kind=='identical' else 32): raise ValueError('incomplete numerical gate')
        worst=max(records,key=lambda z:z['raw']['max_abs'])
        errors.append([kind,len(records),*[f"{max(z[k]['max_abs'] for z in records):.7f}" for k in ['updated','hidden','raw']],
                       f"{max(z['raw']['rmse'] for z in records):.7f}",worst['raw']['worst'][0],f"{min(z['min_cosine'] for z in records):.8f}"])
    phases,bad=phase_breakdown(root/'fusion/phases.jsonl',clips)
    if bad: raise ValueError(bad)
    speed=compare(pairs(timing['full'],timing['reference']),'latency_ms')
    return '\n\n'.join([title,
        f"**Development only.** {e['device']}. Native sm_120, batch 1, FP16. Two dev-clean speakers, one file each, five rotated passes per file after one warmup. No held-out test result or release claim. The 5090 stretch goal is **UNVERIFIED**.",
        f"Source `{e['revision']}`; shared extension `{e['binary_sha256']}`.",
        '## One full pass through the cached decoder',
        'Each trace is a separate transcription of the short debug clip. Launch counts are measured kernels per cached step (total/steps). Step times are medians of clip medians in µs. File times are unprofiled, in ms. Package controls ran separately from the three-mode crossover; do not use them to infer the incremental effect of fusion.',
        table(['Mode','Launches/step',*[labels[p] for p in POSITIONS],'File p50','File p95','Normalized WER','Dev gate'],rows),
        'Forced positions are synthetic where indicated. At n=2, p95 is an interpolation, and a clip-bootstrap interval has very few possible values. Neither estimates population performance reliably.',
        *fusion_comparison(timing,replay,labels,[]),
        f'Same wrapper, full vs reference: {speed[0]} reduction, {speed[1]} speedup. This includes different CUDA arithmetic and cache handling, not just fusion.',
        '## Oracle checks',
        'Two modes, bitwise partition equality required. Errors below are for full vs the SDPA-off teacher. Worst logit index belongs to the largest maximum, not necessarily the largest RMSE.',
        table(['State','Steps','KV max','Hidden max','Logit max','Max RMSE','Logit index','Min cosine'],errors),
        'See `correctness.json` for every position, row, margin and decision, including the separate synthetic silence and 479,999-sample edge test.',
        '## Development speed budget',
        'Uses the independently timed controls block. The removable cost is a same-clip warmup estimate, not an observed speedup. No faster-whisper overhead is transplanted.',
        speed_budget(ext['reference','debug'],timing['faster-whisper'],e['bandwidth_gbs'],controls['matched']),
        '## Denominators and repetitions',
        table(['Mode','Clips; passes','Median RTF','Output tokens / file second (passes)','Peak torch MiB (passes)','Warmup cached ms (passes)'],details),
        table(['Clip','Mode','Median ms','Output tokens','Stop','Output variants'],per_clip),
        'See [measurement definitions](baselines.md). Memory is co-resident torch allocation, not a total peak. Power, clocks and device usage snapshots, raw text and normalized text are in the individual timing records.',
        '## Separate untimed warmup diagnostics',
        'Host and CUDA stream intervals overlap. Cache setup is inside prefill and the scalar stop wait is inside selection. First use can include library setup. Do not add these numbers or treat them as warm file time.',
        phases or 'not run',''])


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=ROOT/'results/development')
    ap.add_argument('--out',type=Path,default=ROOT/'docs/development.md')
    a=ap.parse_args()
    a.out.write_text(dev_report(a.results))
