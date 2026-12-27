"""Predeclared secondary PRO comparison to the fastest working whisper.cpp configuration on debug.

Never a desktop or math-qualified win. Two fresh process pairs. For every speaker and each of
PCM and files: one warmup pair, then two timed pairs. Mirrored launch/arm order on the second
visit. The existing corpus WER, bootstrap and thermal rules apply. Never resample repeated
requests as independent subjects. No alternative decoding options or holdout tuning.
"""
import argparse
from collections import defaultdict
from pathlib import Path
import json
import os
import random
import subprocess
import sys
from tempfile import TemporaryDirectory

from bench.client_corpus import check_frozen, confirm, setting
from bench.client_plan import PLAN, TOKENS, cases, check_output, require
from bench.client_report import contrast
from bench.client_study import Monitor, exchange, workers
from bench.client_worker import load_pcm, pcm_digest
from bench.report import bound
from integrations.whisper_cpp.prepare import MODEL, WORKER, pins
from integrations.whisper_cpp.run import DEVICE, NATIVE, WMK, check_native
from wmk.contract import DATA, read_json, sha, write_json
from wmk.models import verified


def schedule(labels,visit,smoke):
    rng=random.Random(PLAN['order_seed']+visit)
    previous=None
    for i,scope in enumerate(('pcm','file')):
        order=sorted(labels)
        rng.shuffle(order)
        for cid in order:
            for rep in range(-1,1 if smoke else 2):
                a,b=WMK,NATIVE
                if (sorted(labels).index(cid)+rep+i+visit)%2:
                    a,b=b,a
                for j,mode in enumerate((a,b)):
                    yield dict(mode=mode,clip_id=cid,scope=scope,stage='warmup' if rep<0 else 'timed',
                               rep=rep,visit=visit,order=j,predecessor=previous)
                    previous=mode


def record(req,response,metadata,before,after,reference,normalize):
    # The Python PCM worker echoes the digest. A duplicate key must agree
    # rather than being passed to dict() twice or silently overwritten.
    expect={**req,**metadata}
    require(all(response[k]==expect[k] for k in response.keys() & expect.keys()),
            'worker echoed inconsistent request metadata')
    return {**response, **expect, 'before':before, 'after':after, 'reference':reference,
            'normalized_reference':normalize(reference), 'normalized_text':normalize(response['output']['text'])}


def audit(folder, clips, app, smoke):
    seen={}
    last=0
    groups=defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for visit in range(1 if smoke else 2):
        with (folder/f'{visit}.jsonl').open() as f:
            for q in schedule(clips,visit,smoke):
                r=json.loads(f.readline())
                name,cid=q['mode'],q['clip_id']
                require(all(r[k]==v for k,v in q.items()) and r['clip_sha256']==clips[cid]['sha256']
                        and r['reference']==clips[cid]['text'] and last<=r['start_ns']<r['end_ns']
                        and r['latency_ms']==(r['end_ns']-r['start_ns'])/1e6,'incorrect request or clock')
                last=r['end_ns']
                o=r['output']
                if name==NATIVE:
                    check_native(o)
                    require(r['start_ns']<r['ids_end_ns']<=last,'native ID clock')
                else: check_output(name,o,selected_app=app)
                for a in (r['before'],r['after']):
                    require(a['compute_processes']==2 and 0<a['used_mib']<30*1024,'unexpected GPU tenancy or memory')
                if not smoke:require(r['pcm_sha256']==clips[cid]['pcm_f32le_sha256'],'wrong PCM bytes')
                signature=o['selected_ids'],o['text'],o['stop_reason'],r['normalized_text']
                require(seen.setdefault((name,cid),signature)==signature,'unstable word, token or stop')
                if q['stage']=='timed': groups[q['scope']][name][cid].append(r)
            require(not f.read(),'extra measurement')
    reports={}
    for scope,group in groups.items():
        r=contrast((scope,WMK,NATIVE),group,clips,'debug' if smoke else 'accented')
        r['metrics'][NATIVE]['observed_truncated_clips']=sum(v[0]['output']['truncated'] for v in group[NATIVE].values())
        r['disagreements']['stop_reason']=sum(seen[WMK,c][2]!=seen[NATIVE,c][2] for c in clips)
        reports[scope]=r
    return reports


def selected_inputs(opts):
    if opts.smoke:
        return cases('debug'), DATA
    prior = opts.registered
    state=read_json(prior/'evidence.json')
    proof=read_json(prior/'qualification.json')
    frozen=read_json(prior/'freeze.json')
    confirm(frozen['whisper'],frozen['voxtral'],os.environ.get('WMK_FREEZE_ACK'))
    require(state['command']=='pro-accented' and state['status']=='COMPLETE'
            and proof['application']==os.environ['WMK_CLIENT_PLAN']
            and all(sha(prior/k)==v for k,v in state['outputs_sha256'].items()),'need closed primary first')
    return check_frozen(prior,proof), setting('WMK_ACCENTED')


def run(opts):
    from whisper.normalizers import EnglishTextNormalizer
    normal=EnglishTextNormalizer()
    work=opts.work.resolve()
    prior=read_json(opts.debug/'qualification.json')
    app=os.environ['WMK_CLIENT_PLAN']
    require(app==prior['application'] and prior['live']['role']=='development','wrong schedule or role')
    receipt=read_json(work/'build.json')
    require(all(receipt[k]==v for k,v in pins().items()) and receipt['published_ggml_bytes_match'], 'model conversion drift')
    files,base=selected_inputs(opts)
    binary=verified(work/WORKER,receipt['binary_sha256'])
    model=verified(work/MODEL,receipt['ggml_sha256'])
    opts.out.mkdir(parents=True,exist_ok=False)
    proof=dict(status='INCOMPLETE',math_qualified=False,smoke=opts.smoke,application=app,source_sha=sha(__file__),
               build=receipt,workers=[],debug_prior=sha(opts.debug/'qualification.json'),scope=__doc__)
    write_json(opts.out/'evidence.json',proof)
    try:
        with TemporaryDirectory() as tmp:
            registry={}
            hashes={}
            for cid,c in files.items():
                path=verified(base/c['file'],c['sha256'])
                x=load_pcm(path)
                h=hashes[cid]=pcm_digest(x)
                require(len(x)==c['samples'] and (opts.smoke or c['pcm_f32le_sha256']==h),'reader mismatch')
                raw=Path(tmp)/(cid+'.f32le')
                x.tofile(raw)
                registry[cid]=dict(path=str(path),pcm=str(verified(raw,h)),samples=len(x))
            gpu=Monitor(DEVICE)
            for visit in range(1 if opts.smoke else 2):
                cfg=dict(device=DEVICE,threads=4,flash_attn=True)
                with workers() as processes,(opts.out/f'{visit}.jsonl').open('x',buffering=1)as log:
                    for name in ((NATIVE,WMK) if visit==0 else (WMK,NATIVE)):
                        env=os.environ.copy()
                        if name==NATIVE:
                            require(not any(k.startswith('GGML_') for k in env),'unexpected GGML overrides')
                            env.update(GGML_CUDA_CUBLAS_COMPUTE_TYPE='auto',NVIDIA_TF32_OVERRIDE='0')
                        cmd=[binary] if name==NATIVE else [sys.executable,'-m','bench.client_worker',WMK]
                        with (opts.out/f'{visit}-{name}.log').open('x') as err:
                            proc=processes[name]=subprocess.Popen(cmd,env=env,stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                                                                 stderr=err,text=True,bufsize=1)
                        if name==NATIVE:
                            proc.stdin.write(json.dumps(dict(**cfg,model=str(model),clips=registry,tokens=TOKENS))+'\n')
                            proc.stdin.flush()
                        init=exchange(proc,name)
                        if name==NATIVE:
                            require(all(init[k]==v for k,v in cfg.items()) and init['ftype']==1,'native drift')
                        else: require(bound(init['build'],prior['live']),'different decoder')
                        proof['workers'].append(init)
                    for q in schedule(files,visit,opts.smoke):
                        name,cid=q['mode'],q['clip_id']
                        metadata=dict(clip_sha256=files[cid]['sha256'],pcm_sha256=hashes[cid])
                        before=gpu.sample()
                        response=exchange(processes[name],name,dict(**q,**metadata,path=registry[cid]['path']))
                        after=gpu.sample()
                        ref=files[cid]['text']
                        row=record(q,response,metadata,before,after,ref,normal)
                        print(json.dumps(row,allow_nan=False),file=log)
                        if name==NATIVE: check_native(row['output'])
                        else: check_output(name,row['output'],selected_app=app)
                print('completed visit',visit,flush=True)
        reports=audit(opts.out,files,app,opts.smoke)
        proof.update(status='COMPLETE',summary=reports,raw={f.name:sha(f) for f in opts.out.glob('*.jsonl')})
        print([(k,r['reduction'],r['wer_delta_pp']) for k,r in reports.items()])
    except BaseException as exc:
        proof.update(status='FAIL',failure=repr(exc))
        raise
    finally:
        write_json(opts.out/'evidence.json',proof)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--debug',required=True,type=Path)
    p.add_argument('--work',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument('--registered',type=Path)
    group.add_argument('--smoke',action='store_true')
    opts=p.parse_args()
    run(opts)
