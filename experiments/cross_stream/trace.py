"""Ordered Whisper: untimed CUPTI launch smoke on synthetic p=32, not a transcription or benchmark."""
import argparse
import ctypes as c
import json
import os
from pathlib import Path
import sys

if __package__:
    from . import build as producer, synth as s
else:
    import build as producer
    import synth as s

require = s.require
HERE = Path(__file__).resolve().parent
LIB = HERE/'trace_counter.so'
POSITION = 32
COOP, REGULAR, KERNEL, RANGE = 1, 2, 3, 4  # trace_counter.cpp


class Event(c.Structure):
    _fields_ = [(name, c.c_uint64) for name in (
        'kind correlation start end thread cbid device context stream graph node device_launch '
        'launch_type decoder grid block simple first span').split()]


def check(events, drops, stream, attrs, mode, *, extra=False):
    """One call per synchronized drain. Join by correlation, never by temporal proximity."""
    require(not drops, 'dropped activities')
    require(mode in ('direct', 'layerwise') and (not extra or mode == 'direct'), 'mode')
    for e in events:
        require(e.kind in (COOP, REGULAR, KERNEL, RANGE),
                f'unexpected activity kind={e.kind} runtime_cbid={e.cbid}')
    api = sorted((e for e in events if e.kind in (COOP, REGULAR)), key=lambda e: e.start)
    gpu = sorted((e for e in events if e.kind == KERNEL), key=lambda e: e.start)
    calls = [e for e in events if e.kind == RANGE]  # callback order, not buffer order
    schedule = [(0, 32)] if mode == 'direct' else [(i, 1) for i in range(32)]
    require([e.kind for e in api] == [COOP]*len(schedule) + [REGULAR]*extra
            and len(gpu) == len(api), 'wrong launch count or type')
    require([(e.first, e.span) for e in calls] == schedule, 'wrong layer ranges')
    require(len({e.thread for e in api}) == 1, 'cross-thread submission')
    for group in (api, gpu):
        require(all(e.correlation and e.end > e.start > 0 for e in group) and
                all(a.end <= b.start for a, b in zip(group, group[1:])), 'missing or overlapping activity')
    ids = [e.correlation for e in api]
    require(len(set(ids)) == len(ids) and ids == [e.correlation for e in gpu]
            and ids[:len(schedule)] == [e.correlation for e in calls], 'ambiguous or orphan launch')
    require(len({e.context for e in gpu}) == 1 and all(e.device == 0 and e.stream == stream for e in gpu),
            'wrong device/context/stream')
    require(not any(e.graph or e.node or e.device_launch for e in gpu), 'graph activity')
    # CUPTI ActivityLaunchType values, NOT the Nsight SQLite enumeration.
    require(all(e.launch_type == 1 and e.decoder == 1 and e.simple and e.grid == attrs['grid']
                and e.block == attrs['threads'] for e in gpu[:len(schedule)]), 'not the cooperative decoder')
    if extra:
        require(gpu[-1].launch_type == 0 and gpu[-1].decoder == 0, 'expected a regular non-decoder')
    return dict(cooperative_calls=len(calls), kernels=len(gpu), regular_calls=len(api)-len(calls))


def validate(events, drops, stream, attrs, mode, negative):
    counts = check(events, drops, stream, attrs, mode, extra=negative)
    if negative:
        try:
            check(events, drops, stream, attrs, mode)
        except ValueError as exc:
            require(str(exc) == 'wrong launch count or type', 'wrong negative failure')
        else:
            raise ValueError('extra kernel accepted')
        counts['extra_kernel_rejected'] = True
    return counts


def success(code, operation):
    require(code == 0, f'CUPTI {operation} failed ({code})')


def initialize():
    lib = c.CDLL(str(LIB))
    u32, size = c.POINTER(c.c_uint32), c.POINTER(c.c_size_t)
    lib.initialize.argtypes = [c.c_size_t, u32]
    lib.begin_step.argtypes = [c.c_char_p, c.c_void_p, u32]
    lib.end_step.argtypes = [c.POINTER(Event), c.c_size_t, size, size]
    version = c.c_uint32()
    success(lib.initialize(c.sizeof(Event), c.byref(version)), 'initialize')
    return lib, version.value


def profile(t, lib, path, step, args, attrs, mode, negative):
    require(args[7:] == (None, POSITION, 0, 32, mode == 'layerwise', False), 'wrong step ABI')
    sentinel = t.zeros(1, device='cuda') if negative else None
    records, n, dropped = (Event*256)(), c.c_size_t(), c.c_size_t()
    stream, stream_id = t.cuda.current_stream().cuda_stream, c.c_uint32()
    image = os.fsencode(path)  # alive until end_step
    t.cuda.synchronize()
    success(lib.begin_step(image, stream, c.byref(stream_id)), 'begin_step')
    step(*args)
    if negative:
        sentinel.add_(1.)
    t.cuda.synchronize()
    success(lib.end_step(records, len(records), c.byref(n), c.byref(dropped)), 'end_step')
    if negative:
        require(sentinel.item() == 1, 'extra kernel did not run')
    return validate(records[:n.value], dropped.value, stream_id.value, attrs, mode, negative)


def file_hash(path):
    require(path.is_file() and not path.is_symlink(), 'bad input: '+path.name)
    return s.digest(path.read_bytes())


def load(build, screen, arm):
    for root in (build, screen):
        require(root.is_absolute() and root.is_dir() and root.resolve() == root, 'absolute real directory required')
    require(not (build/'build.json').is_symlink(), 'aliased manifest')
    hashes = {k: file_hash(screen/k) for k in ('run.json', 'summary.json', 'SHA256SUMS')}
    summary = s.read(screen, build)  # re-audit protocol, qualification, both rounds and all actual DSOs
    require(not summary['smoke'] and len(summary['rounds']) == 2, 'need completed full screen')
    trials = summary['eligible'][1:]
    require(trials and (arm is None or arm in trials), 'need eligible trial')
    names = ['base'] + (trials if arm is None else [arm])
    raw = json.loads((screen/'run.json').read_bytes())
    require(s.digest(s.encoded(raw)) == hashes['run.json'], 'screen changed')
    manifest = json.loads(raw['manifest_json'])
    require(manifest['base'] == producer.ORIGINAL == manifest['arms']['base']['source']
            and manifest['ordered'] == producer.ORDERED and set(raw['arms']) <= set(producer.ARMS),
            'not the ordered build')
    for n in names:
        record = manifest['arms'][n]
        require(record['arm'] == n and record['spill_free'] is True
                and record['source']['decoder.h'] == producer.ORIGINAL['decoder.h'], 'wrong build arm or ABI')
    return names, raw, dict(screen_sha256=hashes, build_sha256=raw['build_sha256'],
                            binary_sha256={n: raw['binary_sha256'][n] for n in names},
                            plan_sha256={n: s.digest(s.encoded(raw['attributes'][n])) for n in names})


def verify_plan(plan, raw, name):
    attrs = plan.attributes()
    s.check_plan(name, attrs, raw['sm_count'])
    require(s.encoded(attrs) == s.encoded(raw['attributes'][name]), 'plan changed: '+name)
    return attrs


def outputs(args):
    # Outside the drain: match the no-capture screen's full output digests.
    own = args[1]
    values = dict(k=own[:, 0, POSITION], v=own[:, 1, POSITION], hidden=args[3], logits=args[6])
    result = {}
    for key, x in values.items():
        cpu = x.contiguous().cpu()
        result[key] = s.digest(c.string_at(cpu.data_ptr(), cpu.nbytes))
    return result


def execute(t, build, names, raw):
    gpu = t.cuda
    stack = dict(device=gpu.get_device_name(), devices=gpu.device_count(), cc=list(gpu.get_device_capability()),
                 python=list(sys.version_info[:2]), torch=str(t.__version__), cuda=t.version.cuda)
    require(stack == s.STACK and gpu.get_device_properties(0).multi_processor_count == raw['sm_count'],
            'device or stack changed')
    data = s.inputs(t)
    require(s.fingerprint(data) == raw['inputs'], 'synthetic inputs differ')
    lib, version = initialize()
    rows = {}
    for name in names:
        path = build/name/s.SO
        plan = s.extension(path, name)
        attrs = verify_plan(plan, raw, name)
        row = dict(grid=attrs['grid'], threads=attrs['threads'], active_per_sm=attrs['active_per_sm'])
        for case in ('direct', 'layerwise', 'direct_plus_extra'):
            negative = case == 'direct_plus_extra'
            mode = 'direct' if negative else case
            args = s.arguments(t, data, POSITION, mode)
            row[case] = profile(t, lib, path, plan.step, args, attrs, mode, negative)
            expected, = [x['sha256'] for x in raw['validation'][name] if x['p'] == POSITION and x['mode'] == mode]
            require(outputs(args) == expected, 'profiled outputs differ: '+name+' '+case)
        rows[name] = row
    return dict(cupti_api_version=version, arms=rows, dropped=0, copies=0, memsets=0,
                graph_nodes=0, uncorrelated=0, output_hashes_match=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('build', 'screen', 'out'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--arm', help='one eligible trial; default: all eligible trials plus base')
    a = parser.parse_args()
    require(a.out.is_absolute() and a.out.resolve() == a.out, 'absolute real output path required')
    names, raw, identity = load(a.build, a.screen, a.arm)
    helper = file_hash(LIB)
    sources = dict(script_sha256=file_hash(Path(__file__)), counter_source_sha256=file_hash(LIB.with_suffix('.cpp')))
    a.out.mkdir(parents=True, exist_ok=False)
    import torch as t
    t.set_num_threads(1)
    with t.inference_mode(), t.cuda.stream(t.cuda.Stream()):
        result = execute(t, a.build, names, raw)
    require(identity == load(a.build, a.screen, a.arm)[2] and file_hash(LIB) == helper, 'inputs changed')
    receipt = dict(status='PASS', scope=__doc__, shape=s.LARGE, position=POSITION,
                   counter_sha256=helper, **sources, **identity, **result)
    files = {'trace.json': s.encoded(receipt)}
    (a.out/'trace.json').write_bytes(files['trace.json'])
    (a.out/'SHA256SUMS').write_bytes(s.sums(files))
    print('PASS synthetic CUPTI p=32, direct/layerwise/extra-rejected:', ', '.join(names))


if __name__ == '__main__':
    main()
