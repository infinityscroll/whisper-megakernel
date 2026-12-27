"""Independent PRO debug control. Never opens the evaluation cohort or awards a release gate."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from random import Random
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

from bench.client_plan import PLAN, TOKENS, cases, check_output, require
from bench.client_report import contrast
from bench.client_study import Monitor, exchange, workers
from bench.client_worker import load_pcm, pcm_digest
from bench.report import decision_log_ok
from wmk.contract import DATA, read_json, sha, write_json
from wmk.models import verified
from .prepare import CPP, MODEL, WORKER, pins

NATIVE, WMK = 'whisper.cpp', 'wmk-openai'
DEVICE = PLAN['development_device']
PCM = {'174-84280-0009': '3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086',
       '1673-143396-0006': '2b366761d08ef6fe579a8d604a414f12e2bbe63fb4727f847d545c5f9262f3d8'}


def inputs(tmp, smoke):
    debug = cases('debug')
    require(debug.keys() == PCM.keys(), 'changed debug cohort')
    clips = {}
    for cid in list(PCM)[:1 if smoke else 2]:
        clip = debug[cid]
        file = verified(DATA / clip['file'], clip['sha256'])
        pcm = load_pcm(file)
        require(pcm.dtype == '<f4' and pcm.shape == (clip['samples'],) and pcm_digest(pcm) == PCM[cid],
                f'unmatched 16 kHz float32 PCM: {cid}')
        path = tmp / (cid + '.f32le')
        pcm.tofile(path)
        clips[cid] = dict(path=file, pcm=verified(path, PCM[cid]), samples=len(pcm))
    return clips


def schedule(smoke):
    rng = Random(PLAN['order_seed'])
    previous = None
    for scope in ('pcm', 'file'):
        ids = list(PCM)
        if smoke:
            yield dict(mode=NATIVE, clip_id=ids[0], scope=scope, stage='smoke', rep=None, order=0, predecessor=previous)
            previous = NATIVE
            continue
        rng.shuffle(ids)
        first = rng.randrange(2)
        for i, cid in enumerate(ids):
            for rep in range(-1, PLAN['timed_pairs_per_clip']):
                pair = (WMK, NATIVE) if (first + i + rep) % 2 else (NATIVE, WMK)
                for order, mode in enumerate(pair):
                    yield dict(mode=mode, clip_id=cid, scope=scope, stage='warmup' if rep < 0 else 'timed',
                               rep=rep, order=order, predecessor=previous)
                    previous = mode


def check_native(out):
    selected = out['selected_ids']
    eot = out['stop_reason'] == 'eot'
    require(isinstance(out['text'], str) and out['prompt'] == TOKENS['prompt'] and out['cap'] == 224
            and decision_log_ok(out) and out['truncated'] is (not eot)
            and len(selected) == out['decisions'] == out['steps'] + 1
            and out['output_ids'] == (selected[:-1] if eot else selected)
            and all(type(t) is int and 0 <= t < 51866 and t not in TOKENS['always'] for t in selected)
            and selected[0] not in TOKENS['first_only'], 'wrong native decisions')
    # No additional masking: retain the row, but do not score unexpected special/timestamp emissions.
    require(all(t < TOKENS['eot'] for t in out['output_ids']), 'nontext selection; inspect raw IDs')


def review(path, smoke):
    clips = cases('debug')
    samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    signatures, end = {}, 0
    with path.open() as data:
        for expected in schedule(smoke):
            row = json.loads(data.readline())
            cid, name, result = row['clip_id'], row['mode'], row['output']
            require(all(row[k] == v for k, v in expected.items()) and row['clip_sha256'] == clips[cid]['sha256']
                    and row['reference'] == clips[cid]['text'] and row['pcm_sha256'] == PCM[cid], 'request drift')
            require(end <= row['start_ns'] < row['end_ns'] and
                    row['latency_ms'] == (row['end_ns'] - row['start_ns']) / 1e6, 'invalid or overlapping clock')
            end = row['end_ns']
            if name == NATIVE:
                check_native(result)
                require(row['start_ns'] < row['ids_end_ns'] <= end, 'invalid ID timing')
            else:
                check_output(name, result)
            signature = (result['selected_ids'], result['text'], result['stop_reason'])
            require(signatures.setdefault((name, cid), signature) == signature,
                    f'{name} changed output across requests: {cid}')
            for sample in (row['before'], row['after']):
                require(sample['compute_processes'] == (1 if smoke else 2), 'unexpected GPU tenancy')
            if row['stage'] == 'timed':
                samples[row['scope']][name][cid].append(row)
        require(not data.read(), 'unexpected extra requests')
    summary = {}
    for scope, group in samples.items():
        record = contrast((scope, WMK, NATIVE), group, clips, 'debug')
        native = group[NATIVE]
        record['metrics'][NATIVE].update(
            observed_truncated_clips=sum(rows[0]['output']['truncated'] for rows in native.values()),
            median_to_final_id_ms=median(median((r['ids_end_ns'] - r['start_ns']) / 1e6 for r in rows)
                                         for rows in native.values()))
        paired = [(group[WMK][c][0]['output'], native[c][0]['output']) for c in clips]
        for field in ('selected_ids', 'stop_reason'):
            record['disagreements'][field] = sum(a[field] != b[field] for a, b in paired)
        record['disagreements']['stripped_text'] = sum(a['text'].strip() != b['text'].strip() for a, b in paired)
        summary[scope] = record
    return summary


def measure(work, out, state, cfg):
    from whisper.normalizers import EnglishTextNormalizer
    monitor, normalize = Monitor(DEVICE), EnglishTextNormalizer()
    state['driver_version'] = str(monitor.nv.nvmlSystemGetDriverVersion())
    smoke = state['smoke']
    commands = {NATIVE: [work / WORKER]}
    if not smoke:
        commands[WMK] = [sys.executable, '-m', 'bench.client_worker', WMK]
    clips = cases('debug')
    with tempfile.TemporaryDirectory() as tmp, workers() as active, (out / 'debug.jsonl').open('x', buffering=1) as raw:
        sources = inputs(Path(tmp), smoke)
        for name, command in commands.items():
            state['current'] = dict(mode=name, stage='startup')
            env = os.environ.copy()
            if name == NATIVE:
                require(not any(k.startswith('GGML_') or k in ('WHISPER_COMMON_MINIAUDIO_SKIP', 'ANEFORGE_ENCODER')
                                for k in env), 'unset ggml, alternate encoder or reader overrides')
                env.update(GGML_CUDA_CUBLAS_COMPUTE_TYPE=state['cublas_requested'], NVIDIA_TF32_OVERRIDE='0')
            with (out / (name + '.log')).open('x') as log:
                proc = active[name] = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                       stderr=log, text=True, bufsize=1, env=env)
            if name == NATIVE:
                proc.stdin.write(json.dumps(dict(**cfg, model=str(work / MODEL), tokens=TOKENS, clips=sources)) + '\n')
                proc.stdin.flush()
            meta = state['workers'][name] = exchange(proc, name)
            if name == NATIVE:
                require(all(meta[k] == v for k, v in cfg.items()) and meta['ftype'] == 1
                        and 'v' + meta['version'] == CPP['tag'], 'wrong native build or settings')
            else:
                b = meta['build']
                require(b['device'] == DEVICE and b['role'] == 'development'
                        and b['preset'] == PLAN['development_preset'], 'not the ordered PRO client')
        state['current'] = dict(stage='requests')
        write_json(out / 'evidence.json', state)
        for req in schedule(smoke):
            state['current'] = req
            name, cid = req['mode'], req['clip_id']
            info = dict(clip_sha256=clips[cid]['sha256'], pcm_sha256=PCM[cid])
            before = monitor.sample()
            require(before['compute_processes'] == len(active), 'unexpected GPU tenancy')
            reply = exchange(active[name], name, dict(**req, **info, path=sources[cid]['path']))
            after = monitor.sample()
            row = {**req, **info, **reply, 'before': before, 'after': after, 'reference': clips[cid]['text'],
                   'normalized_reference': normalize(clips[cid]['text']), 'normalized_text': normalize(reply['output']['text'])}
            raw.write(json.dumps(row, allow_nan=False) + '\n')
            if name == NATIVE:
                check_native(reply['output'])
    return review(out / 'debug.jsonl', smoke)


def run(work, out, *, smoke, threads, flash_attn, cublas):
    out.mkdir(parents=True)
    cfg = dict(device=DEVICE, threads=threads, flash_attn=flash_attn)
    state = dict(started_utc=datetime.now(timezone.utc).isoformat(), status='INCOMPLETE', smoke=smoke,
                 settings=cfg, workers={}, controller_sha256=sha(__file__), cublas_requested=cublas,
                 math_qualified=False, purpose='PRO debug only; ggml activation/accumulation parity not established')
    write_json(out / 'evidence.json', state)
    try:
        receipt = state['build'] = read_json(work / 'build.json')
        require(all(receipt[k] == v for k, v in pins().items()), 'changed conversion/build inputs')
        verified(work / WORKER, receipt['binary_sha256'])
        start = perf_counter()
        verified(work / MODEL, receipt['ggml_sha256'])
        state['verify_ggml_s'] = perf_counter() - start
        state['summary'] = measure(work, out, state, cfg)
        state.update(current=None, status='COMPLETE', rows_sha256=sha(out / 'debug.jsonl'))
    except BaseException as exc:
        state.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        state['ended_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'evidence.json', state)
    print(json.dumps(state['summary'], indent=2) if not smoke else 'Native smoke complete; no paired score.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path, help='new evidence directory')
    p.add_argument('--smoke', action='store_true', help='only the native worker, first debug speaker, no score')
    p.add_argument('--threads', type=int, choices=(1, 2, 4, 8), default=4)
    p.add_argument('--no-flash', action='store_true')
    p.add_argument('--cublas', choices=('auto', 'f32'), default='auto')
    a = p.parse_args()
    run(a.work.resolve(), a.out.resolve(), smoke=a.smoke, threads=a.threads, flash_attn=not a.no_flash, cublas=a.cublas)
