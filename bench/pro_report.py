"""Second-round, independent RTX PRO 6000 study; does not certify an RTX 5090 run."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median

import numpy as np

from .report import (MODES, WRAPPER, HIDDEN, POSITIONS, table, read_samples, bound, launch_summary,
                     signature, decision_log_ok, corpus, firsts, compare, pairs, quality_difference,
                     clip_medians, mode_metrics, phase_breakdown, speed_budget, literal, check_timing)
from wmk.contract import ROOT, SPEC, sha, read_json, role
from wmk.holdout import HOLDOUT, validate


EXTRA = ['full-cli','faster-shared-audio']


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(root, plan, by_id, modes, ident):
    out = defaultdict(lambda:defaultdict(dict))
    normalized = {}
    passes = []
    for repeat in (0,1):
        folder=root/f'{plan}-{repeat}'
        info=read_json(folder/'evidence.json')
        require(info['status']=='PASS' and info['plan']==plan and info['repeat']==repeat
                and bound(info,ident) and info['matched'], f'wrong run: {folder}')
        if plan=='pro-holdout':
            require(info['comparable'] and info['manifest_sha256']==sha(HOLDOUT), 'wrong validation set')
        require(all(info['validation'][m]=='PASS' for m in modes), 'missing mode validation')
        passes.append(info)
        lines=(folder/'timings.jsonl').read_text().splitlines()
        require(len(lines)==len(by_id)*len(modes)*5, 'missing or extra passes')
        for line in lines:
            r=json.loads(line)
            require(not r.get('error') and r.get('status','PASS')=='PASS', 'failed timing')
            name,clip,rep=r['mode'],r['clip_id'],r['rep']
            require(bound(r,ident) and r['repeat']==repeat and name in modes and clip in by_id
                    and type(rep) is int and 0<=rep<5, 'timing identity')
            require(r['clip_sha256']==by_id[clip]['sha256'] and r['reference']==by_id[clip]['text'], 'wrong file')
            require(normalized.setdefault(clip,r['normalized_reference'])==r['normalized_reference']
                    and normalized[clip].strip(), 'inconsistent normalized reference')
            check_timing(r,by_id[clip])
            key=repeat*5+rep
            require(key not in out[name][clip], 'duplicate repetition')
            shift=list(by_id).index(clip)+rep+3*repeat
            require(r['order']==(modes.index(name)-shift)%len(modes), 'incorrect rotation')
            if name in WRAPPER or name=='full-cli':
                require(decision_log_ok(r) and r['scalar_stop_checks']==len(r['selected_ids']), 'bad decisions')
            out[name][clip][key]=r
    for name in modes:
        for clip in by_id:
            require(len(out[name][clip])==10,'missing repeat')
    return out,passes


def summarize(samples, modes, proofs, replay, labels):
    rows,latencies,errors=[],{},{}
    for name in modes:
        sample=samples[name]
        latency=clip_medians(sample,'latency_ms')
        latencies[name]=median(latency)
        e,w=corpus(list(firsts(sample).values()))
        errors[name]=e
        step_us=[f"{median(clip_medians(replay[name,p],'us')):.1f}" if name in WRAPPER else HIDDEN for p in POSITIONS]
        rows.append([name,proofs.get(name,HIDDEN),*step_us,f'{median(latency):.2f}',f'{np.quantile(latency,.95):.2f}',
                     f'{e}/{w} ({e/w:.2%})','PASS'])
    return table(['Mode','Launches (total/steps)',*labels,'Median ms','p95 ms','WER','Dev checks'],rows),latencies,errors


def paired_table(samples, comparisons):
    rows=[]
    for name in comparisons:
        groups=pairs(samples['full'],samples[name])
        reduction,speed,ci=compare(groups,'latency_ms')
        wins=sum(median(a['latency_ms'] for a,b in g)<median(b['latency_ms'] for a,b in g) for g in groups)
        rows.append([name,wins,reduction,speed])
    return table(['Full vs','Clip wins','Reduction [95% paired CI]','Speedup'],rows)


def data_table(samples,modes):
    rows=[]
    for name in modes:
        sample=samples[name]
        passes=[r for g in sample.values() for r in g.values()]
        toks=sum(r['tokens'] for r in passes)
        rate=toks*1000/sum(r['latency_ms'] for r in passes)
        rtf=median(median(r['latency_ms']/1000/r['duration_s'] for r in g.values()) for g in sample.values())
        peaks=[r['peak_mib'] for r in passes if r.get('peak_mib') is not None]
        device=max(r['after']['used_mib'] for r in passes)
        stops=[r['stop_reason'] for r in firsts(sample).values()]
        rows.append([name,len(passes),toks,f'{rate:.1f}',f'{rtf:.4f}',
                     f'{max(peaks):.1f}' if peaks else HIDDEN,f'{device:.1f}',
                     f"{stops.count('eot')}/{stops.count('length')}" if name in WRAPPER else HIDDEN])
    return table(['Mode','Passes','Returned tokens','Tokens/file s','Median RTF','Torch peak MiB','Device sample MiB','EOT/cap (clips)'],rows)


def measurements(samples,info):
    def summary(pts,key):
        values=[x[key] for x in pts if x.get(key) is not None]
        if not values: return HIDDEN
        return f'{min(values):.1f} / {median(values):.1f} / {max(values):.1f}'
    rows=[]
    for name in MODES:
        points=[r[phase] for g in samples[name].values() for r in g.values() for phase in ('before','after')]
        rows.append([name, *[summary(points,k) for k in ('clock_mhz','mem_mhz','temp_c','power_w','compute_processes')]])
    return ['## Process startup and hardware samples',
            'First loads include on-disk SHA-256 verification. Shared OpenAI weights are loaded once per process and shared across OpenAI paths. Packed decoder conversion is additional to that load. A fresh process does not imply a cold disk cache.',
            table(['Repeat','OpenAI load ms','Additional pack ms','CT2 model load ms'],
                  [[i+1, f"{record['cold_ms']['openai-decode']:.2f}", f"{record['pack_ms']:.2f}",
                    f"{record['cold_ms']['faster-whisper']:.2f}"] for i,record in enumerate(info)]),
            'Min / median / max sampled immediately before and after file passes. NVML sensors can lag and miss spikes; the process count does not establish exclusive physical tenancy.',
            table(['Mode','SM MHz','Memory MHz','°C','Power W','Compute processes'], rows)]


def observed_quality(samples):
    full=firsts(samples['full'])
    comparisons=[]
    for m in MODES[1:]:
        comparison=firsts(samples[m])
        text=sum(full[c]['text']!=r['text'] for c,r in comparison.items())
        words=sum(full[c]['normalized_text']!=r['normalized_text'] for c,r in comparison.items())
        if m in WRAPPER:
            tokens=sum(full[c]['selected_ids']!=r['selected_ids'] for c,r in comparison.items())
        else:
            tokens=HIDDEN
        comparisons.append([m,text,words,tokens])
    return ['Disagreements with full, in clips, using one stable output per speaker. Raw whitespace counts. Native package APIs do not expose the complete decision stream.',
            table(['Control','Raw text','Normalized text','Sampled sequence'],comparisons)]


def report(root):
    if not (root/'pro-holdout-1/evidence.json').exists():
        return '# RTX PRO 6000 independent pilot\n\nNot run. No desktop release claim.\n'
    env=read_json(root/'environment.json')
    require(role(env['device'],env['compute_capability'],env['visible_gpus'])=='development','wrong device')
    valid=read_json(root/'correctness.json')
    require(bound(valid,env) and valid['status']=='PASS' and valid['bitwise_partition_match']
            and not valid['failures'] and valid['gates']==read_json(ROOT/'tests/tolerances.json')['real'], 'numerical gate')
    original=read_json(ROOT/'manifests/audio.json')['clips']
    debug={c['id']:c for c in original if c['split']=='debug'}
    rows=read_json(HOLDOUT)['clips']
    validate(rows,{r['speaker'] for r in original})
    held={r['id']:r for r in rows}
    all_modes=SPEC['modes']
    proofs={}
    for name in WRAPPER:
        trace=read_json(root/f'trace-{name}.json')
        text,ok=launch_summary(trace,name,env,{d['sha256'] for d in debug.values()})
        require(ok and trace['log_sha256']==sha(root/'traces'/f'{name}.json'), 'invalid '+name+' proof')
        proofs[name]=text
    samples,info=load(root,'pro-holdout',held,all_modes,env)
    diagnostics,_=load(root,'pro-debug',debug,all_modes+EXTRA,env)
    replay,bad=read_samples(root/'fusion/replay.jsonl',debug,True)
    require(not bad, 'failed replay')
    labels=[]
    for p in POSITIONS:
        for m in WRAPPER:
            s=replay[m,p]
            require(len(s)==2 and all(len(g)==5 for g in s.values()), 'incomplete replay')
            require(all(bound(r,env) for g in s.values() for r in g.values()), 'wrong replay identity')
        synthetic=sum(r['forced'] for r in firsts(replay['full',p]).values())
        labels.append(f'p={p} µs'+(f' ({synthetic}/2 forced)' if synthetic else ''))
    grid,latencies,errors=summarize(samples,MODES,proofs,replay,labels)
    issues=[]
    for m in all_modes:
        for cid,g in samples[m].items():
            if len({signature(r) for r in g.values()})>1: issues.append(f'{cid}: {m} unstable')
            if m=='layerwise' and any(signature(r)!=signature(samples['full'][cid][k]) for k,r in g.items()):
                issues.append(f'{cid}: partition mismatch')
    rounds=[]
    wins=[]
    for n in range(2):
        stats={m:median(median(g[5*n+i]['latency_ms'] for i in range(5)) for g in samples[m].values()) for m in all_modes}
        wins.append(min(stats,key=stats.get))
        rounds.append([n+1,*[f'{stats[m]:.2f}' for m in all_modes],wins[-1]])
    best=min(latencies,key=latencies.get)
    quality=errors['full']<=errors['faster-whisper']
    reduction=1-latencies['full']/latencies['faster-whisper']
    verdict='UNVERIFIED' if issues else 'HIT' if quality and reduction>=.2 else 'MISSED'
    if len(set(wins))>1: issues.append('point ranking differed between repeats')
    summary=(f"The lowest pooled median was **{best}**. Round winners: {', '.join(wins)}. "
             f"Full vs faster-whisper: **{reduction:+.2%}** latency reduction, **{1/(1-reduction):.3f}×** speedup. "
             f"Development 20% + WER threshold: **{verdict}**. Desktop 5090: **UNVERIFIED**.")
    report=['# Independent development pilot: Whisper large-v3 on RTX PRO 6000',summary,
            '**This is a co-loaded Python process.** The [separate-worker and identical-reader checks](ct2.md) gave smaller differences. Do not interpret the pooled package difference as a kernel-only result or a standalone 20% win.',
            f"{env['device']}; FP16, batch 1, English, greedy. Source `{env['revision']}`; "
            f"extension `{env['binary_sha256']}`. 32 previously unused dev-clean speakers, {sum(r['duration_s'] for r in rows):.2f} seconds. "
            'Two fresh processes, each with a warmup and five rotated timed passes per clip and mode. Each pooled value uses a median of ten passes within each clip, then a median or linear p95 across clips. No test-clean data. This study ranks only the named paths on this machine.',
            '![Latency distribution across independent clips](pro-pilot.svg)',
            '## File and decoder comparison',grid,
            'Step times use matched-prefix **debug** replays (two clips × five repetitions per position), not the independent validation files. Forced continuations are synthetic. Kernel counts come from the short debug transcription. Package internals are not inferred. WER counts each independent clip once.',
            '## Repeat stability (file medians, ms)',table(['Repeat',*all_modes,'Lowest'],rounds),
            '## Paired differences', 'Positive means full was faster. Ratio of pooled clip medians; 10,000 paired speaker bootstrap draws, seed 20250625. Intervals crossing zero are inconclusive, even if one point estimate ranks first.',
            paired_table(samples,[m for m in MODES if m!='full']),quality_difference(pairs(samples['full'],samples['faster-whisper'])),
            '## Incremental effect of crossing layer boundaries',
            table(['Replay','Reduction [95% CI]','Speedup'],[[lab,*compare(pairs(replay['full',p],replay['layerwise',p]),'us')[:2]] for p,lab in zip(POSITIONS,labels)]),
            'The only controlled fusion contrast is full vs layerwise. The package difference includes other work. A file-level advantage over the package does not, by itself, establish a decoder-only win.',
            '## Host and quality checks','; '.join(issues) if issues else 'All ten repetitions had stable per-engine outputs. No full/layerwise token mismatch.',
            data_table(samples,MODES),'Tokens per file second = all returned text tokens divided by summed file-to-text seconds; RTF is median across clips. Memory refers to this co-resident process: torch allocated peak and maximum post-pass device usage respectively. The latter includes non-torch allocations but can miss peaks. Cold load, per-pass clocks, power, temperature, process counts and raw text are in the evidence/JSONL files.',
            *observed_quality(samples),*measurements(samples,info),
            '## Audio sensitivity on two tuning clips',
            'Not the independent result. Both diagnostic paths still open the file inside the timer. `full-cli` uses OpenAI’s FFmpeg subprocess; `faster-shared-audio` gives faster-whisper the same in-process PCM reader as full. This avoids attributing a loader change to the CUDA kernel.',
            table(['Mode','File median ms'],[[m,f"{median(clip_medians(diagnostics[m],'latency_ms')):.2f}"] for m in all_modes+EXTRA]),
            paired_table(diagnostics,['full-cli','faster-whisper','faster-shared-audio']),
            '## Replaceable-work scenarios',speed_budget(samples['reference'],samples['faster-whisper'],info[0]['bandwidth_gbs'],True),
            'Estimates use same-clip diagnostic warmup event sums when they fit the measured wall time, not directly measured time saved. Never add overlapping host and stream intervals.',
            '## Per-clip file medians (ms)',
            table(['ID',*all_modes,'Full output tokens'],[[cid,*[f"{median(r['latency_ms'] for r in samples[m][cid].values()):.2f}" for m in all_modes],samples['full'][cid][0]['tokens']] for cid in held]),
            '## Normalized disagreements with faster-whisper']
    mismatches=[]
    for cid in held:
        a=samples['full'][cid][0]; b=samples['faster-whisper'][cid][0]
        if a['normalized_text']!=b['normalized_text']:
            mismatches.append([cid,*map(literal,[a['normalized_reference'],a['normalized_text'],b['normalized_text']])])
    report.append(table(['Clip','Reference','Full','Package'],mismatches) if mismatches else 'No normalized transcript disagreement between full and faster-whisper.')
    for repeat in (0,1):
        phases,failures=phase_breakdown(root/f'pro-holdout-{repeat}/phases.jsonl',held)
        require(not failures and phases,'missing warmup diagnostics')
        report.extend([f'## Repeat {repeat+1}: separate warmup phases', 'Cache setup is nested in prefill. Stop wait is part of select. Host and GPU intervals can overlap; these are not the primary measurements.',phases])
    return '\n\n'.join(report)+'\n'


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=ROOT/'results/optimized')
    ap.add_argument('--out',type=Path,default=ROOT/'docs/pro-pilot.md')
    args=ap.parse_args()
    args.out.write_text(report(args.results))
