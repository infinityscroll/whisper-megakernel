"""Separate Nsight diagnostic: a single synchronized warm debug file in each resident client."""
import argparse
from contextlib import closing
import ctypes
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys

from wmk.contract import clips, read_json, sha, write_json
from .client_plan import ENCODERS, PLAN, check_manifest, check_output, require
from .client_study import sources
from .client_worker import initialize, invoke
from .report import bound

MODES = [*ENCODERS, *PLAN['controls']]


def union_ns(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        require(type(a) is type(b) is int and 0 <= a < b, 'bad device activity interval')
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def activity(db):
    """GPU to GPU only. Neither a CPU/GPU clock subtraction nor a kernel launch proof."""
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    version, = db.execute("SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_SCHEMA_VERSION'")
    require(re.fullmatch(r'3\.(?:1[89]|2[0-9]|3[01])\.\d+', version[0]), 'unknown Nsight schema')
    if 'DIAGNOSTIC_EVENT' in tables:
        for text, in db.execute('SELECT text FROM DIAGNOSTIC_EVENT'):
            require(not re.search('dropped|lost|truncat|incomplete|overflow', text, re.I), 'possible trace loss')
    prefix = 'CUPTI_ACTIVITY_KIND_'
    types = ('KERNEL', 'MEMCPY', 'MEMSET')
    other = ('RUNTIME', 'DRIVER', 'SYNCHRONIZATION', 'CUDA_EVENT', 'OVERHEAD', 'JIT')
    require(all(not t.startswith(prefix) or t.removeprefix(prefix) in types + other for t in tables),
            'unhandled CUDA activity table')
    intervals, pids, stats = [], set(), {}
    for kind in types:
        name = prefix + kind
        if name not in tables:
            continue
        spans = []
        for begin, end, device, pid in db.execute(f'SELECT start,end,deviceId,globalPid FROM {name}'):
            require(device == 0 and type(pid) is int, 'unexpected device or process')
            spans.append((begin, end))
            pids.add(pid)
        stats[kind] = dict(rows=len(spans), union_ns=union_ns(spans))
        if kind != 'KERNEL':
            stats[kind]['bytes'] = db.execute(f'SELECT COALESCE(SUM(bytes),0) FROM {name}').fetchone()[0]
        intervals.extend(spans)
    require(len(pids) == 1 and stats.get('KERNEL', {}).get('rows') and stats.get('MEMCPY', {}).get('bytes'),
            'expected kernels and transfers in one process')
    busy = union_ns(intervals)
    span = max(b for a, b in intervals) - min(a for a, b in intervals)
    return dict(schema=version[0], activity=stats, gpu_union_ns=busy, first_to_last_gpu_ns=span,
                no_recorded_activity_within_span_ns=span - busy)


def capture(name, target):
    if target.exists():
        raise FileExistsError(target)
    clip, path = next(clips('debug'))
    req = dict(stage='warmup', scope='file', path=str(path))
    engine, sync, meta = initialize(name)
    warm = invoke(name, engine, sync, req)['output']
    rt = ctypes.CDLL('libcudart.so.13')
    sync()
    require(rt.cudaProfilerStart() == 0, 'start profiler')
    try:
        observed = invoke(name, engine, sync, req)
    finally:
        require(rt.cudaProfilerStop() == 0, 'stop profiler')
    out = observed['output']
    check_output(name, out, selected_app=os.environ.get('WMK_CLIENT_PLAN','plain'))
    require(all(out[k] == warm[k] for k in ('text', 'output_ids', 'stop_reason')), 'profile changed output')
    write_json(target, dict(clip_id=clip['id'], clip_sha256=clip['sha256'], worker=meta, profiled=observed))


def summarize(folder, name):
    log, db, raw = [folder / (name + ext) for ext in ('.json', '.sqlite', '.nsys-rep')]
    row = read_json(log)
    require(row['worker']['mode'] == row['profiled']['mode'] == name, 'changed arm')
    if name in ENCODERS:
        proof = read_json(folder / 'qualification.json')
        live = proof['live']
        check_output(name, row['profiled']['output'], selected_app=proof.get('application', 'plain'))
        require(bound(row['worker']['build'], live) and row['worker']['build']['plan'] == live['plan'],
                'changed binary or schedule')
    with closing(sqlite3.connect(db.resolve().as_uri() + '?mode=ro&immutable=1', uri=True)) as conn:
        return dict(**activity(conn), clip_sha256=row['clip_sha256'],
                    sha256={p.name: sha(p) for p in (log, db, raw)})


def run(run_dir, out, development=False):
    out.mkdir(parents=True, exist_ok=False)
    result = dict(status='INCOMPLETE', arms={}, sources_sha256=sources())
    try:
        check_manifest()
        gate = '_qualify-pro' if development else '_qualify'
        subprocess.run([sys.executable, '-m', 'bench.client_study', gate, '--run', str(run_dir),
                        '--out', str(out)], check=True, timeout=480)
        result['qualification_sha256'] = sha(out / 'qualification.json')
        for name in MODES:
            result['current'] = name
            write_json(out / 'activity.json', result)
            stem = str(out / name)
            subprocess.run(['nsys', 'profile', '--trace=cuda,nvtx', '--sample=none', '--cpuctxsw=none',
                            '--cuda-graph-trace=node', '--capture-range=cudaProfilerApi', '--capture-range-end=stop',
                            '--output=' + stem, sys.executable, '-m', 'bench.client_activity', '--worker', name,
                            '--out', stem + '.json'], check=True, timeout=300)
            subprocess.run(['nsys', 'export', '--type=sqlite', '--output=' + stem + '.sqlite', stem + '.nsys-rep'],
                           check=True, timeout=180)
            result['arms'][name] = summarize(out, name)
        result.update(status='COMPLETE', current=None)
    except BaseException as exc:
        result.update(status='FAIL', error=f'{type(exc).__name__}: {exc}')
        raise
    finally:
        write_json(out / 'activity.json', result)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument('--run', type=Path)
    group.add_argument('--worker', choices=MODES)
    group.add_argument('--check', action='store_true')
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--development', action='store_true', help='ordered PRO diagnostic only')
    args = ap.parse_args()
    if args.worker:
        capture(args.worker, args.out)
    elif args.check:
        archive = read_json(args.out / 'activity.json')
        require(archive['status'] == 'COMPLETE' and archive['sources_sha256'] == sources() and
                archive['qualification_sha256'] == sha(args.out / 'qualification.json') and
                archive['arms'] == {m: summarize(args.out, m) for m in MODES}, 'activity archive drift')
        print('Client activity replay matched', sha(args.out / 'activity.json'))
    else:
        run(args.run, args.out, args.development)
