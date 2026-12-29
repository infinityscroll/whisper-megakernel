"""Synthetic cached-step screen for ordered Whisper. --check needs only the stdlib."""
import argparse
import ctypes
from hashlib import sha256
import importlib.util
import json
import math
from pathlib import Path
import random
import re
from statistics import median
import sys


LARGE = L, W, H, C, A, N = (32, 1280, 20, 448, 1500, 51866)
POSITIONS = [4, 32, 128, 447]
MODES = ['direct_capture', 'layerwise_capture', 'layerwise', 'direct', 'repeat']
ROUNDS, BLOCKS, REPS, DRAWS = 2, 12, 3, 4096
SEED = 290417
DEVICE = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
SO = '_wmk.cpython-312-x86_64-linux-gnu.so'
STACK = dict(device=DEVICE, devices=1, cc=[12, 0], python=[3, 12], torch='2.15.0+cu132', cuda='13.2')
ORDERED = dict(name=DEVICE, compute_capability=[12, 0], cooperative=True, warp_size=32,
               binary_version=120, threads=256, value_tile=32, load_bits=128, grid_factor=3,
               keys4=False, norm_early=True, local_self=False, paired_down=True, striped_input=False,
               split_v=False, fused_probabilities=True, down_lookahead=False, values8=True,
               key_tile=True, no_allocate=False, prefetch=False, local_norm=True, striped=True,
               unroll=4, v_unroll=1, clock_probe=False, dynamic_shared_bytes=0)
INPUTS = ['embedding', 'position', 'affine', 'weights', 'tied', 'prior', 'cross']
GUARDS = {'prefix_k', 'prefix_v', 'future_k', 'future_v', 'cross_k', 'cross_v', 'token', 'nonconstant'}
NO_GRID = 'cooperative grid not resident'


def require(ok, what):
    if not ok:
        raise ValueError(what)


def encoded(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, indent=2) + '\n').encode()


def digest(data):
    return sha256(data).hexdigest()


def digests(values, keys):
    require(set(values) == set(keys) and all(re.fullmatch('[0-9a-f]{64}', x) for x in values.values()),
            'missing or malformed digest')


def protocol(smoke):
    require(type(smoke) is bool, 'smoke mode')
    return dict(script_sha256=digest(Path(__file__).read_bytes()), shape=list(LARGE), seed=SEED,
                smoke=smoke, positions=POSITIONS[:1] if smoke else POSITIONS, modes=MODES,
                rounds=0 if smoke else ROUNDS, blocks=BLOCKS, calls_per_visit=REPS, bootstrap=DRAWS)


def names(arms):
    require(isinstance(arms, list) and 2 <= len(arms) <= 6 and arms[0] == 'base'
            and len(set(arms)) == len(arms) and all(re.fullmatch('[a-z0-9][a-z0-9_-]*', n) for n in arms),
            'expected base followed by 1 to 5 distinct trial names')


def check_binaries(record, arms):
    text, actual = record['manifest_json'], record['binary_sha256']
    require(digest(text.encode()) == record['build_sha256'], 'manifest digest')
    manifest = json.loads(text)['arms']
    digests(actual, arms)
    require(len(set(actual.values())) == len(arms), 'duplicate binary')
    for name in arms:
        require(manifest[name].get('arm', name) == name and manifest[name]['binary_sha256'] == actual[name],
                'build manifest mismatch: ' + name)


def binaries(root, arms):
    names(arms)
    require(root.is_absolute(), 'absolute build directory required')
    text = (root/'build.json').read_bytes()
    actual = {}
    for name in arms:
        path = root/name/SO
        require(not path.parent.is_symlink() and not path.is_symlink() and path.is_file()
                and list(path.parent.glob('_wmk*.so')) == [path], 'ambiguous extension: ' + name)
        actual[name] = digest(path.read_bytes())
    record = dict(manifest_json=text.decode(), build_sha256=digest(text), binary_sha256=actual)
    check_binaries(record, arms)
    return record


def check_plan(name, attrs, sms):
    trial = {k: v for k, v in attrs.items() if k.startswith('trial')}
    require(trial == ({} if name == 'base' else {'trial_cross_stream': name}), 'wrong arm: ' + name)
    expected = dict(ORDERED, sm_count=sms, grid=3*sms)
    require(encoded({k: attrs[k] for k in expected}) == encoded(expected), 'not ordered: ' + name)
    require(type(attrs['active_per_sm']) is int and attrs['active_per_sm'] >= 3
            and attrs['kernel_max_threads'] >= 256, 'residency: ' + name)


def extension(path, name):
    spec = importlib.util.spec_from_file_location(name+'._wmk', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    require(path.samefile(module.__file__), 'wrong loaded module')
    return module.Plan(*LARGE)


# CUDA-only generation. IID samples directly in native storage: column permutations
# of independent weights and the VALUES8 permutation are distribution-preserving.
def inputs(t):
    rng = t.Generator(device='cuda').manual_seed(SEED)

    def uniform(shape, bound, dtype=t.half):
        return t.empty(shape, device='cuda', dtype=dtype).uniform_(-bound, bound, generator=rng)

    embed = uniform((N, W), .04, t.float32)
    tied = embed.half().view(-1, 4, 32, 2).transpose(1, 2).contiguous().view_as(embed)
    pos = uniform((C, W), .02, t.float32)
    affine = uniform((6*L+2, W), .01, t.float32)
    affine[::2].fill_(1)
    weights = uniform((L, 14*W*W+10*W), math.sqrt(3/W))
    weights[:, 10*W*W:14*W*W].mul_(.5)  # down projection has 4x fan-in
    return (embed, pos, affine, weights, tied), uniform((L, 2, C, W), 1.5), uniform((L, 2, A, W), 1.5)


def fingerprint(data):
    def tensor_hash(x):
        h = sha256()
        for part in x.view(-1).split((32 << 20)//x.element_size()):
            cpu = part.cpu()
            h.update((ctypes.c_char * cpu.nbytes).from_address(cpu.data_ptr()))
        return h.hexdigest()
    params, prior, cross = data
    return dict(zip(INPUTS, map(tensor_hash, (*params, prior, cross)), strict=True))


def arguments(t, data, p, mode):
    params, prior, cross = data

    def poison(*shape, dtype=t.half):
        return t.full(shape, math.nan, device='cuda', dtype=dtype)

    own = prior.clone()
    own[:, :, p].fill_(math.nan)  # fail finite check if any appended element is unwritten
    token = t.tensor([1234+p], dtype=t.int64, device='cuda')
    return (params, own, cross.clone(), poison(W), poison(3*W+max(4*W, H*max(C, A))), token,
            poison(N, dtype=t.float32), poison(L, W) if mode.endswith('_capture') else None,
            p, 0, L, mode.startswith('layerwise'), False)


def negatives(step, args):
    for bad, message in [(args[:8]+(3,)+args[9:], 'invalid range or position'),
                         (args[:6]+(args[6][:-1],)+args[7:], 'logits')]:
        try:
            step(*bad)
        except ValueError as err:
            require(message in str(err), 'unexpected binding error')
        else:
            raise ValueError('invalid input accepted: '+message)
    return ['position_3', 'short_logits']


def observe(t, args, data, reference, name, mode):
    """Byte equality is the gate, not a floating comparison or a hash comparison."""
    _, own, cross, hidden, _, token, logits, capture, p, *_ = args
    _, prior, original = data
    checks = {'token': token.item() == 1234+p, 'nonconstant': bool(logits.max() != logits.min())}
    for j, label in enumerate(('k', 'v')):
        for part, x, y in [('prefix', own[:, j, :p], prior[:, j, :p]),
                           ('future', own[:, j, p+1:], prior[:, j, p+1:]),
                           ('cross', cross[:, j], original[:, j])]:
            checks[part+'_'+label] = t.equal(x.view(t.int16), y.view(t.int16))
    outputs = dict(k=own[:, 0, p], v=own[:, 1, p], hidden=hidden, logits=logits)
    if capture is not None:
        outputs['layers'] = capture
        checks['last_layer'] = t.equal(capture[-1].view(t.int16), hidden.view(t.int16))
    payload = {}
    for key, x in outputs.items():
        cpu = x.contiguous().cpu()
        checks['finite_'+key] = bool(t.isfinite(cpu).all())
        payload[key] = ctypes.string_at(cpu.data_ptr(), cpu.nbytes)
    if not reference:
        require(name == 'base' and mode == MODES[0], 'missing reference')
        reference.update(payload)
    return dict(arm=name, p=p, mode=mode, checks=checks,
                sha256={k: digest(v) for k, v in payload.items()},
                exact={k: v == reference[k] for k, v in payload.items()})


def failures(row, name, p, mode, ref):
    require(set(row) == {'arm', 'p', 'mode', 'checks', 'sha256', 'exact'} and type(row['p']) is int
            and (row['arm'], row['p'], row['mode']) == (name, p, mode), 'misordered qualification')
    capture = mode.endswith('_capture')
    fields = {'k', 'v', 'hidden', 'logits'} | ({'layers'} if capture else set())
    guards = GUARDS | {'finite_'+k for k in fields} | ({'last_layer'} if capture else set())
    digests(row['sha256'], fields)
    checks = row['checks']
    require(set(checks) == guards and all(type(x) is bool for x in checks.values()), 'missing check')
    exact = {k: row['sha256'][k] == ref[k] for k in fields}
    require(encoded(row['exact']) == encoded(exact), 'contradictory byte comparison')
    return sorted(k for k, ok in {**checks, **exact}.items() if not ok)


def schedule(arms, r):
    """Every pair sees each relative order six times per position and round."""
    rng = random.Random(SEED+r)
    names = rng.sample(arms, len(arms))
    for b in range(BLOCKS):
        for p in rng.sample(POSITIONS, len(POSITIONS)):
            k = (b//2 + POSITIONS.index(p) + r) % len(names)
            order = names[k:]+names[:k]
            for name in (order[::-1] if b % 2 else order):
                yield b, p, name


def measure(t, arms, states, r):
    stream = t.cuda.current_stream()
    visits = []
    for b, p, name in schedule(arms, r):
        step, args = states[name, p]
        require(args[7] is None and args[8:] == (p, 0, L, False, False), 'not direct')
        start, end = t.cuda.Event(enable_timing=True), t.cuda.Event(enable_timing=True)
        start.record(stream); end.record(stream)  # force lazy event creation before warm-up
        visits.append((b, p, name, step, args, start, end))
    for _, _, _, step, args, _, _ in visits[:2*len(arms)*len(POSITIONS)]:
        step(*args)
    require(REPS == 3, 'timed calls are unrolled')
    for _, _, _, step, args, start, end in visits:
        start.record(stream)
        step(*args)
        step(*args)
        step(*args)
        end.record(stream)
    stream.synchronize()
    return [dict(block=b, p=p, arm=name, ms=start.elapsed_time(end))
            for b, p, name, _, _, start, end in visits]


def statistics(rows, arms, r):
    blocks = {n: [0.]*BLOCKS for n in arms}
    for row, (b, p, name) in zip(rows, schedule(arms, r), strict=True):
        ms = row['ms']
        require(encoded(row) == encoded(dict(block=b, p=p, arm=name, ms=ms)) and
                type(ms) is float and math.isfinite(ms) and ms > 0, 'invalid event visit')
        blocks[name][b] += ms*1000/(REPS*len(POSITIONS))
    report = {}
    for name, times in blocks.items():
        report[name] = dict(block_us=times, median_us=median(times))
        if name != 'base':
            delta = [100*(1-trial/base) for trial, base in zip(times, blocks['base'])]
            rng = random.Random(SEED+100+r)
            samples = sorted(median(rng.choices(delta, k=BLOCKS)) for _ in range(DRAWS))
            report[name].update(block_reduction_pct=delta, median_reduction_pct=median(delta),
                                paired_95_pct=[samples[DRAWS//40], samples[-1-DRAWS//40]])
    return report


def audit(raw):
    require(set(raw) == {'protocol', 'arms', 'stack', 'manifest_json', 'build_sha256', 'binary_sha256',
                         'sm_count', 'attributes', 'inputs', 'negative_controls', 'validation', 'rounds',
                         'peak_reserved_bytes'}, 'invalid run fields')
    cfg, arms = raw['protocol'], raw['arms']
    names(arms)
    require(encoded(cfg) == encoded(protocol(cfg['smoke'])), 'different protocol or script')
    require(encoded(raw['stack']) == encoded(STACK), 'wrong target')
    sms = raw['sm_count']
    require(type(sms) is int and sms > 0 and 0 < raw['peak_reserved_bytes'] < (20 << 30), 'device limits')
    check_binaries(raw, arms)
    digests(raw['inputs'], INPUTS)
    require(set(raw['attributes']) == set(raw['validation']) == set(arms), 'arm inventory')
    require(raw['negative_controls'] == ['position_3', 'short_logits'], 'missing negatives')
    eligible, excluded, refs = [], {}, {}
    for n in arms:
        attrs = raw['attributes'][n]
        rows = iter(raw['validation'][n])
        if attrs == NO_GRID:
            excluded[n] = NO_GRID
        else:
            check_plan(n, attrs, sms)
            for p, mode in ((p, m) for p in cfg['positions'] for m in MODES):
                row = next(rows, None)
                require(row is not None, 'missing validation')
                if n == 'base' and mode == MODES[0]:
                    refs[p] = row['sha256']
                bad = failures(row, n, p, mode, refs[p])
                if bad:
                    excluded[n] = dict(p=p, mode=mode, failed=bad)
                    break
        require(not list(rows), 'unexpected validation')
        require('base' not in excluded, 'baseline failed')
        if n not in excluded:
            eligible.append(n)
    rounds = []
    for r, batch in zip(range(cfg['rounds'] if len(eligible) > 1 else 0), raw['rounds'], strict=True):
        require(set(batch) == {'round', 'visits', 'post'} and type(batch['round']) is int
                and batch['round'] == r, 'round order')
        for row, (name, p) in zip(batch['post'], ((n, p) for n in eligible for p in POSITIONS), strict=True):
            require(not failures(row, name, p, 'post', refs[p]), 'post-round corruption')
        rounds.append(statistics(batch['visits'], eligible, r))
    return dict(smoke=cfg['smoke'], eligible=eligible, excluded=excluded, rounds=rounds)


def execute(t, root, raw):
    plans, states, refs = {}, {}, {}
    arms = raw['arms']
    for n in arms:
        try:
            plan = extension(root/n/SO, n)
        except RuntimeError as e:
            if n == 'base' or str(e) != NO_GRID:
                raise
            raw['attributes'][n] = NO_GRID
            continue
        attrs = plan.attributes()
        check_plan(n, attrs, raw['sm_count'])
        plans[n], raw['attributes'][n] = plan, attrs
    data = inputs(t)
    raw['inputs'] = fingerprint(data)
    active = list(plans)
    for p in raw['protocol']['positions']:
        refs[p] = {}
        for n in active[:]:
            step = plans[n].step
            for mode in MODES:
                if mode != 'repeat':
                    args = arguments(t, data, p, mode)
                if n == 'base' and p == 4 and mode == MODES[0]:
                    raw['negative_controls'] = negatives(step, args)
                step(*args)
                row = observe(t, args, data, refs[p], n, mode)
                raw['validation'][n].append(row)
                if not all(row['checks'].values()) or not all(row['exact'].values()):
                    require(n != 'base', 'baseline mismatch: '+str(row))
                    active.remove(n)
                    print('excluded', n, p, mode, row, flush=True)
                    break
            else:
                states[n, p] = step, args  # only the qualified no-capture direct state survives
        print('validated', p, active, flush=True)
    if len(active) > 1:
        for r in range(raw['protocol']['rounds']):
            visits = measure(t, active, states, r)
            post = [observe(t, states[n, p][1], data, refs[p], n, 'post') for n in active for p in POSITIONS]
            raw['rounds'].append(dict(round=r, visits=visits, post=post))
            require(all(all(x['checks'].values()) and all(x['exact'].values()) for x in post), 'post-round corruption')
            print('completed round', r, flush=True)
    require(raw['inputs'] == fingerprint(data), 'immutable inputs changed')
    raw['peak_reserved_bytes'] = t.cuda.max_memory_reserved()


def sums(files):
    return ''.join(f'{digest(v)}  {k}\n' for k, v in files.items()).encode()


def save(out, raw):
    files = {'run.json': encoded(raw), 'summary.json': encoded(audit(raw))}
    for k, v in files.items():
        (out/k).write_bytes(v)
    (out/'SHA256SUMS').write_bytes(sums(files))


def read(out, root=None):
    files = {k: (out/k).read_bytes() for k in ('run.json', 'summary.json')}
    require((out/'SHA256SUMS').read_bytes() == sums(files), 'receipt checksum')
    raw = json.loads(files['run.json'])
    require(encoded(raw) == files['run.json'], 'noncanonical log')
    summary = audit(raw)
    require(encoded(summary) == files['summary.json'], 'stale summary')
    if root is not None:
        for k, v in binaries(root, raw['arms']).items():
            require(raw[k] == v, 'build changed: '+k)
    return summary


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--build', type=Path)
    ap.add_argument('--arms', nargs='+')
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.check:
        if a.arms or a.smoke:
            ap.error('--check takes --out and optionally --build')
    else:
        if not a.arms or not a.build:
            ap.error('need --build and --arms')
        identity = binaries(a.build, a.arms)
        a.out.mkdir(parents=True, exist_ok=False)
        import torch as t
        t.set_num_threads(1)  # small CPU readback checks, never timed
        gpu = t.cuda
        stack = dict(device=gpu.get_device_name(), devices=gpu.device_count(), cc=list(gpu.get_device_capability()),
                     python=list(sys.version_info[:2]), torch=str(t.__version__), cuda=t.version.cuda)
        require(stack == STACK, 'unexpected target: '+str(stack))
        raw = dict(protocol=protocol(a.smoke), arms=a.arms, stack=stack, **identity,
                   sm_count=gpu.get_device_properties(0).multi_processor_count,
                   attributes={}, validation={n: [] for n in a.arms}, rounds=[])
        try:
            with t.inference_mode(), gpu.stream(gpu.Stream()):
                execute(t, a.build, raw)
            require(identity == binaries(a.build, a.arms), 'build changed during run')
            save(a.out, raw)
        except Exception:
            (a.out/'incomplete.json').write_bytes(encoded(raw))
            raise
    result = read(a.out, a.build)
    print(json.dumps(result, sort_keys=True))
    require(len(result['eligible']) > 1, 'no trial survived')


if __name__ == '__main__':
    main()
