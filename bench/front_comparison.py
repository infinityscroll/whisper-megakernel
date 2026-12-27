"""Development-only resident application selection. All timings from separate interpreters."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import random
from statistics import median
import subprocess
import sys
from time import perf_counter_ns

from wmk.contract import ROOT, clips, read_json, sha, write_json
from bench.client_study import exchange, workers, Monitor
from bench.client_plan import APPLICATIONS as MODES

GRAPH_ARMS = ('prefill', 'all-graphs')
SEED = 20261227
PAIRS = 12


def plan(names, labels, pairs):
    rng = random.Random(SEED)
    for block in range(pairs):
        rows = list(labels)
        rng.shuffle(rows)
        for i, label in enumerate(rows):
            for k, boundary in enumerate(('file', 'pcm')):
                # Reverse each pair, and alternate which boundary begins on each schedule.
                order = names if (block + k + labels.index(label)) % 2 == 0 else names[::-1]
                for index, name in enumerate(order):
                    yield dict(block=block, label=label, boundary=boundary, order=index, mode=name)


def measure(rows, names, labels):
    if [r['request'] for r in rows] != list(plan(names,labels,PAIRS)):
        raise ValueError('incomplete or reordered application trial')
    ref = {}
    table = {}
    for row in rows:
        key = row['request']['label']
        if row['transcript'] != ref.setdefault(key,row['transcript']):
            raise ValueError('transcript, stop or input differs')
        if not 0 < row['wall_ms'] < 60_000 or row['telemetry']['used_mib'] >= 30*1024:
            raise ValueError('timeout or memory budget violation')
    for scope in ('pcm','file'):
        times = {n: {k: [] for k in labels} for n in names}
        for r in rows:
            q = r['request']
            if q['boundary']==scope:
                times[q['mode']][q['label']].append(r['wall_ms'])
        def metric(indices):
            return [median(median(t[i] for i in indices) for t in times[n].values()) for n in names]
        indices = range(PAIRS)
        a,b = metric(indices)
        rng=random.Random(SEED)
        draws=[]
        for _ in range(10000):
            control,candidate=metric(rng.choices(indices,k=PAIRS))
            draws.append(1-candidate/control)
        draws.sort()
        table[scope]=dict(control_ms=a,candidate_ms=b, reduction=1-b/a, speedup=a/b,
                          per_clip={n:{k:median(t) for k,t in times[n].items()} for n in names},
                          paired_block_95=[draws[249],draws[9749]])
    file=table['file']
    # A development screen, not a speaker confidence interval or an accuracy claim.
    admit=(file['reduction']>=0.01 and file['paired_block_95'][0]>0 and table['pcm']['reduction']>=0
           and all(file['per_clip'][names[1]][k] <= 1.01*file['per_clip'][names[0]][k] for k in labels))
    return dict(timings=table, selected=names[int(admit)], arms=list(names), admissible=admit)


def worker(name):
    from wmk.transcriber import Transcriber
    from wmk.audio import load_pcm
    from wmk.doctor import diagnose
    import torch
    frontend,decoder=MODES[name]
    meta=diagnose(role='development', preset='ordered')
    source={c['id']:(path,load_pcm(path)) for c,path in clips('debug')}
    t0=perf_counter_ns()
    model=Transcriber(frontend=frontend,decoder=decoder)
    torch.cuda.synchronize()
    print(json.dumps(dict(mode=name,init_ms=(perf_counter_ns()-t0)/1e6,graph_info=model.graph_info,
                          build=meta)),flush=True)
    for raw in sys.stdin:
        r=json.loads(raw)
        if r['mode']!=name or r['boundary'] not in ('file','pcm'):
            raise ValueError('unexpected request')
        path,x=source[r['label']]
        torch.cuda.synchronize()
        t=perf_counter_ns()
        y=(model.transcribe_file_result(path) if r['boundary']=='file' else model.transcribe_result(x))
        torch.cuda.synchronize()
        ms=(perf_counter_ns()-t)/1e6
        if y.mode!=decoder or y.frontend!=frontend or y.backend!='openai':
            raise ValueError('backend changed')
        transcript=dict(pcm_f32le=sha256(x.astype('<f4',copy=False).tobytes()).hexdigest(),file_sha256=sha(path),
                        ids=y.selected_ids,text=y.text,stop=y.stop_reason,decisions=y.decisions,steps=y.steps)
        print(json.dumps(dict(mode=name,request=r,transcript=transcript,wall_ms=ms,
                              timing=y.timings_ms,peak_reserved=torch.cuda.max_memory_reserved())),flush=True)


def run(d,pilot,short):
    candidates = ('short',) if short else GRAPH_ARMS
    d.mkdir(exist_ok=False,parents=True)
    labels=[row['id'] for row,_ in clips('debug')]
    result=dict(status='INCOMPLETE',driver_sha256=sha(Path(__file__)),seed=SEED,
                scope='development only, paired timing blocks on two clips; not population intervals',
                pairs=1 if pilot else PAIRS, screens=[],initializations=[], candidates=candidates)
    incumbent='plain'
    try:
        for i,name in enumerate(candidates):
            names = (incumbent,name)
            with workers() as active, (d/f'pair{i}.jsonl').open('x') as f:
                samples = []
                init = {}
                for arm in (names if i==0 else names[::-1]):
                    proc=active[arm]=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',arm],
                            stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True)
                    init[arm]=exchange(proc,arm)
                if init[incumbent]['build']!=init[name]['build']:
                    raise ValueError('inconsistent builds')
                gpu=Monitor(init[name]['build']['device'])
                result['initializations'].append(init)
                warmed = {}
                for q in plan(names,labels,1):
                    row=exchange(active[q['mode']],q['mode'],q)
                    if row['transcript']!=warmed.setdefault(q['label'],row['transcript']):
                        raise ValueError('different warmup outcome')
                for q in plan(names,labels,result['pairs']):
                    row=exchange(active[q['mode']],q['mode'],q)
                    if row['transcript']!=warmed[q['label']]:
                        raise ValueError('changed response')
                    row['telemetry']=gpu.sample()
                    print(json.dumps(row, allow_nan=False),file=f,flush=True)
                    samples.append(row)
                report=measure(samples,names,labels) if not pilot else dict(selected=name,arms=names)
                incumbent=report['selected']
                result['screens'].append(report)
                print(i,report,flush=True)
        result.update(status='PILOT' if pilot else 'MEASURED',selected=None if pilot else incumbent,
                      raw_sha256=[sha(d/f'pair{i}.jsonl') for i in range(len(candidates))])
    except BaseException as exc:
        result['error']=repr(exc)
        raise
    finally:
        write_json(d/'summary.json',result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    task=p.add_mutually_exclusive_group(required=True)
    task.add_argument('--out',type=Path)
    task.add_argument('--worker',choices=MODES)
    task.add_argument('--check',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--short',action='store_true',help='standalone short-tail vs eager screen')
    args=p.parse_args()
    if args.worker:
        worker(args.worker)
    elif args.check:
        summary=read_json(args.check/'summary.json')
        labels=[row['id'] for row in read_json(ROOT/'manifests/audio.json')['clips'] if row['split']=='debug']
        candidates=('short',) if args.short else GRAPH_ARMS
        if (summary['status']!='MEASURED' or len(summary['screens'])!=len(candidates)
                or tuple(summary.get('candidates',GRAPH_ARMS)) != candidates):
            raise ValueError('not a completed screen')
        keep='plain'
        for i,name in enumerate(candidates):
            path=args.check/f'pair{i}.jsonl'
            if sha(path)!=summary['raw_sha256'][i]:
                raise ValueError('changed samples')
            rows=[json.loads(r) for r in path.read_text().splitlines()]
            report=measure(rows,(keep,name),labels)
            if report!=summary['screens'][i]:
                raise ValueError('changed decision')
            keep=report['selected']
        if keep!=summary['selected']:
            raise ValueError('changed final selection')
        print('verified',keep)
    else:
        run(args.out,args.pilot,args.short)
