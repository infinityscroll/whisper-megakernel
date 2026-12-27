"""The one timing harness. File passes are synchronized, isolated replay uses event pairs."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import whisper
from whisper.normalizers import EnglishTextNormalizer

from wmk.contract import ROOT, SPEC, clips, read_json, write_json, sha
from wmk.environment import configure, identity
from wmk.audio import load_pcm
from wmk.holdout import HOLDOUT, files as holdout_files
from wmk.inference import Pipeline, Phases, cache_dict, mel_for_file
from wmk.models import load_openai, load_faster
from wmk.options import DECODE, TRANSCRIBE, FASTER
from wmk.replay import Replays
from wmk.runtime import State, Workspace, step, _control

WRAPPER = SPEC['modes'][:3]
CONTROLS = ['reference', 'openai-decode', 'openai-transcribe', 'faster-whisper']


def rotate(modes, index):
    cut = index % len(modes)
    return modes[cut:] + modes[:cut]


def append(path, row):
    with path.open('a') as fp:
        fp.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def wall(fn):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    value = fn()
    torch.cuda.synchronize()
    return value, (time.perf_counter_ns()-start)*1e-6


class Telemetry:
    """Outside the timed interval. Samples are not advertised as an exact peak."""
    def __init__(self):
        try:
            import pynvml as nv
            nv.nvmlInit()
            self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
            self.nv = nv
        except Exception:
            self.nv = None

    def read(self):
        free,total = torch.cuda.mem_get_info()
        out = dict(used_mib=(total-free)/2**20,total_mib=total/2**20)
        if self.nv:
            nv,g = self.nv,self.gpu
            fields = {'power_w':lambda:nv.nvmlDeviceGetPowerUsage(g)/1000,
                      'clock_mhz':lambda:nv.nvmlDeviceGetClockInfo(g,nv.NVML_CLOCK_SM),
                      'mem_mhz':lambda:nv.nvmlDeviceGetClockInfo(g,nv.NVML_CLOCK_MEM),
                      'temp_c':lambda:nv.nvmlDeviceGetTemperature(g,nv.NVML_TEMPERATURE_GPU),
                      'compute_processes':lambda:len(nv.nvmlDeviceGetComputeRunningProcesses(g))}
            for name,fn in fields.items():
                try: out[name] = fn()
                except nv.NVMLError: out[name] = None
        return out


def one(mode, pipe, fw, path, phases=None):
    if mode in WRAPPER:
        return pipe._run(path,mode,phases=phases)
    # Inputs are preverified <=30s manifest files. Path, not a preloaded waveform.
    effective = None
    if mode == 'openai-decode':
        row = pipe.model.decode(mel_for_file(path),whisper.DecodingOptions(**DECODE))
        text,ids = row.text,row.tokens
    elif mode == 'openai-transcribe':
        row = pipe.model.transcribe(str(path),**TRANSCRIBE)
        text = row['text']
        ids = [i for s in row['segments'] for i in s['tokens']]
    elif mode in ('faster-whisper','faster-shared-audio'):
        # Secondary check includes the same in-process file decode *in* the timer.
        audio = load_pcm(path) if mode=='faster-shared-audio' else str(path)
        generator, info = fw.transcribe(audio,**dict(FASTER,suppress_tokens=[-1]))
        segments = list(generator)
        text = ''.join(s.text for s in segments)
        ids = [i for s in segments for i in s.tokens]
        options = info.transcription_options
        effective = {name:getattr(options,name) for name in ('beam_size','best_of','patience','temperatures',
                    'log_prob_threshold','no_speech_threshold','compression_ratio_threshold','suppress_tokens',
                    'suppress_blank','max_new_tokens','without_timestamps','word_timestamps','condition_on_previous_text')}
        if (info.language != 'en' or tuple(options.temperatures) != (0.0,) or
                sorted(options.suppress_tokens) != pipe.ids['always'] or options.max_new_tokens is not None):
            raise ValueError('different faster-whisper decoding contract')
    else:
        raise ValueError(mode)
    return dict(mode=mode,text=text,tokens=len(ids),output_ids=ids,selected_ids=None,
                stop_reason='unobservable',effective=effective)


def replay(pipe, run, dest, base):
    out = dest/'replay.jsonl'
    if out.exists(): raise FileExistsError(out)
    for idx,(row,path) in enumerate(clips('debug')):
        source = Replays(run/'replays',row['id'])
        common = source.read('common')
        features, cross = [torch.as_tensor(common[k],device='cuda') for k in ('features','cross')]
        if read_json(source.index)['source']['clip_sha256'] != sha(path):
            raise ValueError('clip hash changed')
        ws = Workspace.allocate()
        logits = torch.empty(SPEC['vocab'],device='cuda')
        for pos in SPEC['positions']:
            ref = source.read(pos)
            token = torch.tensor([int(ref['prefix'][-1])],device='cuda')
            prior = torch.as_tensor(ref['prior'],device='cuda')
            own = torch.empty((32,2,448,1280),device='cuda',dtype=torch.half)
            for rep in range(-1,SPEC['timed_passes']):
                for order,mode in enumerate(rotate(WRAPPER,idx+rep)):
                    own[:,:,:pos].copy_(prior)
                    req = State(pipe.weights,own,cross,pos)
                    hooks = []
                    if mode == 'reference':
                        cache,hooks = pipe.model.install_kv_cache_hooks(cache_dict(pipe.model,own,cross,pos))
                    start,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    try:
                        start.record()
                        if mode == 'reference':
                            result = pipe.model.decoder(token[None],features,kv_cache=cache)[0,0]
                        else:
                            result = (step if mode=='full' else _control)(token,pos,req,ws,logits)
                        end.record()
                        end.synchronize()
                    finally:
                        for hook in hooks: hook.remove()
                    if not torch.isfinite(result).all(): raise RuntimeError('nonfinite replay')
                    if rep>=0:
                        append(out,dict(**base,mode=mode,clip_id=row['id'],rep=rep,order=order,
                                        position=pos,forced=bool(ref['forced']),us=1000*start.elapsed_time(end)))


def assert_verified(run,base,role):
    if base['role']!=role: raise RuntimeError(f'wrong hardware: expected {role}')
    if read_json(run/'trace-positive.json')['status']!='PASS' or read_json(run/'trace-negative.json')['status']!='FAIL':
        raise RuntimeError('missing verifier probes')
    for name in ['memcheck','synccheck']:
        if 'ERROR SUMMARY: 0 errors' not in (run/(name+'.log')).read_text():
            raise RuntimeError('sanitizer check missing')
    for name in ['correctness','trace-full','trace-layerwise','trace-reference']:
        item = read_json(run/(name+'.json'))
        if (item['status']!='PASS' or any(item[k]!=base[k] for k in ('binary_sha256','device','revision'))
                or (name.startswith('trace-') and item['scope']!='transcription')):
            raise RuntimeError(f'incomplete gate: {name}')


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--plan',choices=['smoke','controls','fusion','evaluation','pro-debug','pro-holdout','pro-audio'],required=True)
    ap.add_argument('--repeat',choices=[0,1],type=int,default=0)
    args = ap.parse_args()
    configure()
    run = args.run
    plan = args.plan
    base = identity()
    pro=plan.startswith('pro-')
    if args.repeat and not pro: ap.error('--repeat is only for the PRO study')
    if plan=='evaluation': assert_verified(run,base,'release')
    if pro: assert_verified(run,base,'development')
    dest = run if plan=='evaluation' else run/(f'{plan}-{args.repeat}' if pro else plan)
    dest.mkdir(parents=True,exist_ok=True)
    if any((dest/name).exists() for name in ['timings.jsonl','phases.jsonl','evidence.json']):
        raise FileExistsError('use a new run directory')
    modes = dict(controls=CONTROLS,fusion=WRAPPER).get(plan,SPEC['modes'])
    if plan=='pro-debug': modes=modes+['full-cli','faster-shared-audio']
    if plan=='pro-audio': modes=['full','faster-shared-audio']
    dataset = list(holdout_files()) if plan in ('pro-holdout','pro-audio') else list(clips('test' if plan=='evaluation' else 'debug'))
    if plan == 'smoke': dataset=dataset[:1]
    norm, telemetry = EnglishTextNormalizer(), Telemetry()
    model, open_ms = wall(load_openai)
    pipe, pack_ms = wall(lambda: Pipeline(model))
    fw, fw_ms = wall(load_faster) if any(m.startswith('faster-') for m in modes) else (None,None)
    cold = {m:(fw_ms if m.startswith('faster-') else open_ms+(pack_ms if m in WRAPPER or m=='full-cli' else 0)) for m in modes}
    check = read_json(run/'correctness.json') if (run/'correctness.json').exists() else {}
    validation = {m:(check.get('status','NOT RUN') if m in ['full','layerwise'] else 'NOT RUN') for m in modes}
    evidence = dict(**base,plan=plan,repeat=args.repeat,cold_ms=cold,pack_ms=pack_ms,matched=False,comparable=False,
                    validation=validation,options={'decode':DECODE,'transcribe':TRANSCRIBE,'faster':FASTER},
                    manifest_sha256=sha(HOLDOUT if plan in ('pro-holdout','pro-audio') else ROOT/'manifests/audio.json'),
                    wrapper_pcm='PyAV s16 mono 16k, per-file',status='INCOMPLETE')
    if (run/'bandwidth.json').exists(): evidence['bandwidth_gbs']=read_json(run/'bandwidth.json')['bandwidth_gbs']
    write_json(dest/'evidence.json',evidence)
    if plan in ('fusion','evaluation'): replay(pipe,run,dest,base)
    def timed_call(m, path, phases):
        if m!='full-cli': return one(m,pipe,fw,path,phases)
        pipe.loader=whisper.load_audio
        try:
            output=pipe._run(path,'full')
            output['mode']=m
            return output
        finally:
            pipe.loader=load_pcm

    failed = set()
    counts = 1 if plan=='smoke' else SPEC['timed_passes']
    for idx,(clip,path) in enumerate(dataset):
        cache = {}
        for rep in range(-1,counts):
            for order,mode in enumerate(rotate(modes,idx+rep+args.repeat*3)):
                fields = dict(**base,rep=rep,order=order,clip_id=clip['id'],mode=mode,duration_s=clip['duration_s'],
                              clip_sha256=clip['sha256'],repeat=args.repeat)
                phases = Phases() if rep==-1 and mode in WRAPPER else None
                try:
                    before = telemetry.read()
                    torch.cuda.reset_peak_memory_stats()
                    row,ms = wall(lambda:timed_call(mode,path,phases))
                    after = telemetry.read()
                    peak = torch.cuda.max_memory_allocated()/2**20
                    if max(peak,after['used_mib']) > read_json(ROOT/'manifests/gpu.json')['device_budget_gib']*1024:
                        raise MemoryError('5090 working memory budget exceeded')
                    if rep<0:
                        if phases:
                            stats = phases.report()
                            append(dest/'phases.jsonl',dict(**fields,phases=stats))
                            cache[mode] = (row['selected_ids'],sum(r['stream_ms'] for r in stats if r['phase'].startswith('decoder_step:')))
                        continue
                    estimated = None
                    if mode in cache and row['selected_ids']==cache[mode][0] and cache[mode][1]<=ms:
                        estimated=cache[mode][1]
                    fields.update(row)
                    fields.update(latency_ms=ms, normalized_text=norm(row['text']),normalized_reference=norm(clip['text']),
                                  peak_mib=peak if not mode.startswith('faster-') else None, cached_ms=estimated,
                                  before=before,after=after,reference=clip['text'])
                except Exception as e:
                    failed.add(mode)
                    fields.update(status='FAIL',error=str(e))
                    print(mode,'FAIL',str(e)[:200],flush=True)
                append(dest/'timings.jsonl',fields)
        print(clip['id'],plan,'completed',flush=True)
        if failed and plan not in ('pro-holdout','pro-audio'): break
    for m in modes:
        if m in failed: validation[m]='FAIL'
        elif m not in ('full','layerwise') and not failed: validation[m]='PASS'
    evidence.update(matched=not failed and fw is not None,comparable=not failed and plan in ('evaluation','pro-holdout','pro-audio'),
                    status='FAIL' if failed else 'PASS')
    write_json(dest/'evidence.json',evidence)
    if failed: raise SystemExit('failed modes: '+','.join(sorted(failed)))


if __name__=='__main__': main()
