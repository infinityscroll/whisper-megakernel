"""Batch-one client controller. Run via scripts/client-study.sh on an already qualified host."""
import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import perf_counter_ns

from wmk.contract import ROOT, clips, read_json, sha, write_json
from .bridge_report import bridge_rows
from .client_corpus import check_frozen, freeze, setting
from .client_plan import (ENCODERS, MANIFEST, PLAN, blocks, cases, check_manifest, check_release,
                          cold_request, direct_options, guard_split, preset, require, application)
from .client_report import Audit, markdown, review
from .client_worker import load_pcm, pcm_digest
from .isolated import receive
from .report import bound


def sources():
    paths = [MANIFEST, ROOT / 'tests/gpu/test_endpoint_cuda.py', ROOT / 'scripts/client-study.sh',
             *sorted((ROOT / 'bench').glob('client*.py')),
             *sorted((ROOT / 'python/wmk').glob('*.py')),
             *(ROOT / 'bench' / x for x in ('isolated.py', 'ct2_bridge.py', 'report.py'))]
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def qualify(run, out, target):
    # A short-lived process: don't leave a spare CUDA context on the card during measurements.
    from wmk.doctor import diagnose
    from wmk.environment import identity
    # pybind capability tuple -> archived JSON list
    live = json.loads(json.dumps(diagnose(role=target, preset=preset(target))))
    from .benchmark import assert_verified
    assert_verified(run, identity(), target)
    env, checks = (read_json(run / name) for name in ('environment.json', 'correctness.json'))
    traces = {name: read_json(run / f'trace-{name}.json')
              for name in ('positive', 'negative', 'full', 'reference', 'layerwise')}
    oracle = check_release(env, live, checks, traces, target=target)
    subprocess.run([str(ROOT / 'scripts/verify-traces.sh'), str(run), str(run)], check=True, timeout=300)
    files = ['environment.json', 'correctness.json', 'synccheck.log', 'memcheck.log',
             *(f'trace-{name}.json' for name in traces)]
    selected = os.environ.get('WMK_CLIENT_PLAN', 'plain')
    application('wmk-openai', selected)
    require(target == 'development' or selected == 'plain', 'desktop starts with original portable path')
    write_json(out / 'qualification.json', dict(live=live, oracle=oracle, application=selected,
               verified_sha256={name: sha(run / name) for name in files}))


def check_bridge(out, proof):
    raw = read_json(out / 'bridge-debug.json')
    require(bound(raw, proof['live']) and raw['ct2_generate'] == direct_options(448), 'changed bridge')
    bridge_rows(raw, cases('debug'), 10)
    # Compare the fresh public workers against the separate identical-feature run as well.
    proof['bridge'] = {}
    for clip in raw['clip_results']:
        bridge = [s['ids'] for s in clip['samples'] if s['engine'] == 'bridge']
        require(all(ids == bridge[0] for ids in bridge), 'different encoded/file bridge IDs')
        proof['bridge'][clip['clip_id']] = dict(hybrid=bridge[0], stock=clip['stock_ids'])


class Monitor:
    def __init__(self, device):
        import pynvml as nv
        nv.nvmlInit()
        require(nv.nvmlDeviceGetCount() == 1, 'require one physical GPU visible to NVML')
        self.gpu = nv.nvmlDeviceGetHandleByIndex(0)
        self.nv = nv
        require(nv.nvmlDeviceGetName(self.gpu) == device, 'unexpected NVML device')

    def sample(self):
        nv, gpu = self.nv, self.gpu
        return dict(used_mib=nv.nvmlDeviceGetMemoryInfo(gpu).used / 2**20,
                    sm_mhz=nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_SM),
                    mem_mhz=nv.nvmlDeviceGetClockInfo(gpu, nv.NVML_CLOCK_MEM),
                    temp_c=nv.nvmlDeviceGetTemperature(gpu, nv.NVML_TEMPERATURE_GPU),
                    power_w=nv.nvmlDeviceGetPowerUsage(gpu) / 1000,
                    compute_processes=len(nv.nvmlDeviceGetComputeRunningProcesses(gpu)))


@contextmanager
def deadline(seconds, label):
    def expired(*_):
        raise TimeoutError(f'{label} after {seconds}s')
    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def exchange(proc, mode, request=None):
    seconds = PLAN['startup_timeout_s' if request is None else 'request_timeout_s']
    with deadline(seconds, mode):
        if request is not None:
            proc.stdin.write(json.dumps(request) + '\n')
            proc.stdin.flush()
        response = receive(proc, mode)
    if response.get('error'):
        raise RuntimeError(f"{mode}: {response['error']}")
    return response


@contextmanager
def workers():
    active = {}
    try:
        yield active
        for proc in active.values():
            proc.stdin.close()
        for name, proc in active.items():
            require(proc.wait(timeout=30) == 0, f'{name} worker exit')
    finally:
        for proc in active.values():
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            proc.stdin.close()
            proc.stdout.close()


def measure(split, out, state, proof, monitor, normalize):
    # No test-clean waveform or hypothesis before strict qualification AND the short public-client run.
    guard_split(split, proof['live'])
    inputs = {clip['id']: (clip, str(path)) for clip, path in clips('debug', split)}
    if split == 'accented':
        inputs.update({cid: (clip, str(setting('WMK_ACCENTED') / clip['file']))
                       for cid, clip in proof['accented'].items()})
    pcm = {cid: pcm_digest(load_pcm(path)) for cid, (_, path) in inputs.items()}
    for cid, (clip, _) in inputs.items():
        require(pcm[cid] == clip.get('pcm_f32le_sha256', pcm[cid]), 'unmatched exported PCM')
    state['pcm'][split] = pcm
    audit = Audit(split, proof, pcm)
    path = out / f'{split}.jsonl'
    with path.open('x', buffering=1) as raw:
        for launch, block in blocks(split, audit.cohort):
            with workers() as active:
                for expected in [*(cold_request(n, block) for n in launch), *block]:
                    mode, cid = expected['mode'], expected['clip_id']
                    state['current'] = dict(split=split, **expected)
                    clip, file = inputs[cid]
                    before = monitor.sample()
                    extra = {}
                    if expected['stage'] == 'cold':
                        start = perf_counter_ns()
                        proc = active[mode] = subprocess.Popen([sys.executable, '-m', 'bench.client_worker', mode],
                                                              stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                              text=True, bufsize=1)
                        extra['worker'] = exchange(proc, mode)
                    response = exchange(active[mode], mode, dict(**expected, path=file, clip_sha256=clip['sha256'],
                                                                  pcm_sha256=pcm[cid],
                                                                  last_end_sample=clip.get('last_end_sample')))
                    after = monitor.sample()
                    if expected['stage'] == 'cold':
                        extra['spawn_to_first_ms'] = (response['end_ns'] - start) / 1e6
                    row = {**expected, **response, **extra, 'before': before, 'after': after,
                           'clip_sha256': clip['sha256'], 'reference': clip['text'],
                           'normalized_reference': normalize(clip['text']),
                           'normalized_text': normalize(response['output']['text'])}
                    raw.write(json.dumps(row, allow_nan=False, ensure_ascii=False) + '\n')
                    audit.add(expected, row)
                    state['coverage'][mode] = 'partial'
            print(split, block[0]['repeat'], *block[0]['pair'], 'complete', flush=True)
            write_json(out / 'evidence.json', state)
    # Validate what actually reached disk, with the same offline reader used for reproduction.
    return review(path, split, proof, pcm)


def finish(out, state):
    check_manifest()
    require(state['status'] == 'COMPLETE' and state['sources_sha256'] == sources(), 'incomplete or changed study')
    proof = read_json(out / 'qualification.json')
    check_bridge(out, proof)
    require(state['splits'] == JOBS[state['command']][1], 'wrong corpus for command')
    if state['command'] == 'pro-accented':
        proof['accented'] = check_frozen(out, proof)
    for name, digest in state['outputs_sha256'].items():
        require(sha(out / name) == digest, f'changed output: {name}')
    for split in state['splits']:
        summary = review(out / f'{split}.jsonl', split, proof, state['pcm'][split])
        require(read_json(out / f'{split}.json') == summary, 'score drift')
        print(split, markdown(summary), sep='\n')


JOBS = {'debug': ('_qualify', ['debug']), 'evaluate': ('_qualify', ['debug', 'test']),
        'pro-debug': ('_qualify-pro', ['debug']), 'pro-accented': ('_qualify-pro', ['accented'])}


def run_study(run, out, command):
    gate, splits = JOBS[command]
    out.mkdir(parents=True, exist_ok=False)
    engines = list(ENCODERS) + PLAN['controls']
    state = dict(status='INCOMPLETE', started_utc=datetime.now(timezone.utc).isoformat(),
                 sources_sha256=sources(), command=command, splits=splits,
                 pcm={}, current=dict(stage='qualification'), coverage={n: 'untested' for n in engines},
                 unavailable=PLAN['untested'])
    write_json(out / 'evidence.json', state)
    try:
        check_manifest()
        subprocess.run([sys.executable, '-m', 'bench.client_study', gate, '--run', str(run), '--out', str(out)],
                       check=True, timeout=480)
        proof = read_json(out / 'qualification.json')
        state['current'] = dict(stage='CUDA client termination, parity and reset probes')
        with (out / 'client-tests.log').open('x') as log:
            subprocess.run([sys.executable, '-m', 'pytest', '-q', 'tests/gpu/test_endpoint_cuda.py'],
                           stdout=log, stderr=subprocess.STDOUT, check=True, timeout=300)
        state['current'] = dict(stage='shared CT2 features, debug')
        subprocess.run([sys.executable, '-m', 'bench.ct2_bridge', '--out', str(out / 'bridge-debug.json')],
                       check=True, timeout=300)
        check_bridge(out, proof)
        from whisper.normalizers import EnglishTextNormalizer
        device = proof['live']['device']
        monitor, normalize = Monitor(device), EnglishTextNormalizer()
        outputs = ['qualification.json', 'client-tests.log', 'bridge-debug.json']
        if command == 'pro-accented':
            state['current'] = dict(stage='joint protected freeze')
            prior = setting('WMK_PRO_DEBUG')
            previous = read_json(prior / 'evidence.json')
            require(previous['command'] == 'pro-debug', 'need successful PRO debug preflight')
            finish(prior, previous)
            require(read_json(prior/'qualification.json').get('application','plain') == proof['application'],
                    'candidate changed since pro-debug')
            proof['accented'] = freeze(out, prior, proof)
            outputs.extend(['freeze.json', 'references/live-corpus.json'])
        for split in state['splits']:
            state['current'] = dict(stage='input', split=split)
            summary = measure(split, out, state, proof, monitor, normalize)
            write_json(out / f'{split}.json', summary)
            (out / f'{split}.md').write_text(f'# {split}: batch-one resident large-v3, FP16, {device}\n\n'
                                             + markdown(summary) + '\n')
            outputs.extend(f'{split}.{suffix}' for suffix in ('jsonl', 'json', 'md'))
        state.update(current=None, status='COMPLETE', coverage={n: 'tested' for n in engines},
                     outputs_sha256={name: sha(out / name) for name in outputs})
        finish(out, state)
    except BaseException as exc:
        state.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        if state.get('current') and 'mode' in state['current']:
            state['coverage'][state['current']['mode']] = 'failed'
        raise
    finally:
        state['ended_utc'] = datetime.now(timezone.utc).isoformat()
        write_json(out / 'evidence.json', state)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=[*JOBS, 'check', '_qualify', '_qualify-pro'])
    parser.add_argument('--run', type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.command == 'check':
        finish(args.out, read_json(args.out / 'evidence.json'))
    elif not args.run:
        parser.error('--run required')
    elif args.command in ('_qualify', '_qualify-pro'):
        qualify(args.run, args.out, 'development' if args.command == '_qualify-pro' else 'release')
    else:
        run_study(args.run, args.out, args.command)
