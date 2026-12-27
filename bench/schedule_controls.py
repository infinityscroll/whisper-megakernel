"""Gated, role-specific SM120 debug controls; never selects a release configuration."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import random
from time import perf_counter_ns

from wmk.contract import MODELS, ROOT, SPEC, read_json, sha, write_json
from wmk.schedules import MODES


SEED = 20261227
IDENTITY = ('device', 'revision', 'binary_sha256', 'role', 'visible_gpus', 'compute_capability')


def orders(seed):
    """Two randomized Williams squares. Every directed within-row pair occurs twice."""
    rng = random.Random(seed)
    for _ in range(2):
        labels = list(MODES)
        rng.shuffle(labels)
        for i in rng.sample(range(4), 4):
            yield [labels[(i+j) % 4] for j in (0, 1, 3, 2)]


def assignment(plan, p):
    """Static ownership counts from decoder.cu, NOT measured traffic or waits."""
    if p not in SPEC['positions']:
        raise ValueError('unknown replay position')
    grid, warps = plan['grid'], plan['threads'] // 32

    def jobs(total, width=warps):
        waves, tail = divmod(total, grid*width)
        return dict(Counter(waves*width + max(0, min(width, tail - i*width)) for i in range(grid)))

    waits = 482 - 97*plan['local_norm'] - 64*plan['fused_probabilities']
    return dict(grid_sync_calls={'full': waits, 'group8': waits-3, 'layerwise': waits-31, 'graph32': waits-31},
                logical_bytes_per_step=dict(cross_k=32*1500*1280*2, cross_v=32*1500*1280*2,
                                            mlp_weights=32*2*5120*1280*2, vocabulary_weights=51866*1280*2),
                jobs_to_ctas_per_invocation=dict(self_qkv_rows=jobs(3840), self_score_keys=jobs(20*(p+1)),
                    cross_score_tiles=jobs(20*(188 if plan['key_tile'] else 1500)),
                    value_tiles=jobs(40, 1), mlp_up_rows=jobs(5120),
                    mlp_down_rows=jobs(1280, warps//2 if plan['paired_down'] else warps),
                    vocabulary_rows=jobs(51866)), cross_tile_keys=8 if plan['key_tile'] else 1)


def require_same(record, expected, keys=IDENTITY):
    if any(record[k] != expected[k] for k in keys):
        raise ValueError('mixed device, revision, binary or experiment identity')


def qualification(run, base, preset):
    """Recheck *original* evidence, not the presence of one PASS file."""
    from wmk.doctor import check_plan
    from wmk.trace import verify
    from .benchmark import assert_verified

    env = read_json(run/'environment.json')
    require_same(env, base)
    check_plan(env['hardware'], role=base['role'], preset=preset)
    if base['role'] == 'release' and not env['pinned_release_stack']:
        raise ValueError('requires pinned desktop stack')
    assert_verified(run, base, base['role'])
    correct = read_json(run/'correctness.json')
    require_same(correct, base)
    if (correct['failures'] or not correct['release_recheck'] or not correct['bitwise_partition_match']
            or correct['gates'] != read_json(ROOT/'tests/tolerances.json')['real']):
        raise ValueError('incomplete original numerical gates')
    fusion = read_json(run/'fusion/evidence.json')
    require_same(fusion, base)
    if fusion['status'] != 'PASS' or fusion['plan'] != 'fusion':
        raise ValueError('run the original paired controls first')
    files = ['environment.json', 'correctness.json', 'fusion/evidence.json', 'memcheck.log', 'synccheck.log']
    for label in ('positive', 'negative', 'reference', 'layerwise', 'full'):
        stem = run/'traces'/label
        log = stem.with_suffix('.json')
        require_same(read_json(log), base)
        summary = read_json(run/f'trace-{label}.json')
        mode = 'full' if label in ('positive', 'negative') else label
        raw = stem.with_suffix('.nsys-rep')
        try:
            checked = verify(stem.with_suffix('.sqlite'), mode, log, raw)
        except ValueError as e:
            if (label != 'negative' or str(e) != 'wrong layer range count for mode'
                    or summary['error'] != str(e) or summary['raw_sha256'] != sha(raw)):
                raise
        else:
            if label == 'negative' or json.loads(json.dumps(checked)) != summary:
                raise ValueError(f'trace gate changed: {label}')
        files.append(f'trace-{label}.json')
    return {name: sha(run/name) for name in files}


def check_request(args):
    if os.environ.get('WMK_PRESET') != args.preset or os.environ.get('WMK_ROLE') != args.role:
        raise ValueError('export the exact WMK_PRESET and WMK_ROLE')
    if (args.role, args.preset) not in {('development', 'ordered'), ('release', 'portable'), ('release', 'ordered')}:
        raise ValueError('unsupported role or preset')
    if (args.role == 'release' and args.preset == 'ordered') != (args.portable_run is not None):
        raise ValueError('only ordered desktop requires --portable-run; start with portable on 5090')


def preflight(args, result):
    from wmk.doctor import diagnose
    from wmk.environment import identity

    check_request(args)
    base = identity()
    if base['role'] != args.role:
        raise ValueError('wrong hardware role')
    result['portable_gates'] = None
    if args.portable_run is not None:
        prior = read_json(args.portable_run/'environment.json')
        require_same(prior, base, tuple(k for k in IDENTITY if k != 'binary_sha256'))
        if prior['binary_sha256'] == base['binary_sha256']:
            raise ValueError('portable and ordered cannot be the same binary')
        result['portable_gates'] = qualification(args.portable_run, prior, 'portable')
    doctor = diagnose(role=args.role, preset=args.preset)
    require_same(doctor, base)
    env = read_json(args.run/'environment.json')
    if (json.loads(json.dumps(doctor['plan'])) != env['hardware'] or doctor['math'] != env['math']
            or doctor['torch'] != env['torch'] or doctor['cuda'] != env['cuda']):
        raise ValueError('active plan or math stack differs from original controls')
    result.update(**base, preset=args.preset, plan=doctor['plan'], extension=doctor['extension'],
                  torch=doctor['torch'], cuda=doctor['cuda'], driver=doctor['driver'],
                  model=MODELS['openai'], math=doctor['math'], gates=qualification(args.run, base, args.preset))
    binding = (*IDENTITY, 'preset', 'gates', 'portable_gates', 'harness_sha256', 'extension', 'driver')
    if args.measure or args.trace:
        directory = args.out.parent
        gate = read_json(directory/'preflight.json')
        require_same(gate, result, binding)
        if gate['task'] != 'preflight' or gate['status'] != 'PASS':
            raise ValueError('control smoke preflight required')
        result['smoke_sha256'] = {}
        for name in ('pytest', 'memcheck', 'synccheck'):
            path = directory/f'{name}.log'
            text = path.read_text()
            if (' passed' not in text or ' failed' in text or ' skipped' in text
                    or (name != 'pytest' and 'ERROR SUMMARY: 0 errors' not in text)):
                raise ValueError(f'missing schedule smoke or sanitizer failure: {name}')
            result['smoke_sha256'][name] = sha(path)
    if args.measure:
        from .schedule_controls_trace import audit
        result['control_traces'] = {}
        qualified = read_json(args.run/'correctness.json')['clips']
        for mode in ('group8', 'graph32'):
            stem = args.out.parent/mode
            log = read_json(stem.with_suffix('.json'))
            require_same(log, result, (*binding, 'smoke_sha256'))
            if log['plan'] != env['hardware']:
                raise ValueError('control trace plan changed')
            (clip, chain), = log['chains'].items()
            full, = [row for row in qualified[clip]['audio'] if row['mode'] == 'full' and row['attention'] == 'stock']
            require_same(chain, full, ('selected_ids', 'input_ids', 'positions', 'stop_reason', 'text'))
            result['control_traces'][mode] = audit(stem, mode)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run', required=True, type=Path, help='same-build completed session-a and session-b')
    ap.add_argument('--role', required=True, choices=('release', 'development'))
    ap.add_argument('--preset', required=True, choices=('portable', 'ordered'))
    ap.add_argument('--portable-run', type=Path, help='prior portable qualification, only for ordered desktop')
    ap.add_argument('--out', required=True, type=Path, help='fresh JSON path')
    task = ap.add_mutually_exclusive_group(required=True)
    task.add_argument('--preflight', action='store_true', help='check original evidence before smoke testing')
    task.add_argument('--encoder', action='store_true', help='untimed fixed-shape OpenAI encoder capture parity')
    task.add_argument('--trace', choices=('group8', 'graph32'), help='Nsight Systems, no timing rows')
    task.add_argument('--probe', choices=SPEC['positions'], type=int, help='Nsight Compute, direct full only')
    task.add_argument('--measure', action='store_true', help='requires both separate node-level captures')
    args = ap.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.touch(exist_ok=False)
    paths = ['python/wmk/schedules.py', 'python/wmk/doctor.py', 'python/wmk/runtime.py',
             'python/wmk/inference.py', 'python/wmk/trace.py', 'bench/schedule_controls.py',
             'bench/schedule_controls_device.py', 'bench/schedule_controls_trace.py',
             'scripts/profile-controls.sh', 'tests/gpu/test_schedule_controls_cuda.py',
             'bench/schedule_controls_counters.py']
    task_name = next(name for name in ('measure', 'probe', 'trace', 'preflight', 'encoder') if getattr(args, name))
    result = dict(status='INCOMPLETE', qualified=False, scope='debug cached decoder only',
                  task=task_name,
                  mode=args.trace, probe=args.probe, seed=SEED, stage='preflight',
                  harness_sha256={p: sha(ROOT/p) for p in paths})
    write_json(args.out, result)
    try:
        start = perf_counter_ns()
        preflight(args, result)
        result['preflight_ms'] = (perf_counter_ns() - start)/1e6
        write_json(args.out, result)
        if not args.preflight:
            from .schedule_controls_device import execute
            execute(args, result)
        result.update(stage='finished', status='PASS')
    except BaseException as e:
        result.update(status='FAIL', error=f'{type(e).__name__}: {e}')
        raise
    finally:
        write_json(args.out, result)
    print(args.out, result['task'], result['status'], '(diagnostic only)')


if __name__ == '__main__':
    main()
