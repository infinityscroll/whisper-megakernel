"""Offline audit of dedicated *post-prefill* control traces. Not a one-kernel proof."""
import argparse
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from wmk.contract import Decisions, ROOT, read_json, sha
from wmk.doctor import DEVICES
from wmk.schedules import GROUPS
from wmk.trace import (_ADJACENT, _CUPTI, _QUERIES, _TID_MASK, _check, _kind, _schema,
                       _scope, _sha256, _unique_keys)


def checked_log(log, mode):
    _check(mode in ('group8', 'graph32') and log['mode'] == mode and log['task'] == 'trace'
           and log['status'] == 'PASS' and log['qualified'] is False, 'wrong or incomplete capture')
    clip = next(c for c in read_json(ROOT/'manifests/audio.json')['clips'] if c['split'] == 'debug')
    _check(log['role'] in DEVICES and log['device'] == DEVICES[log['role']]
           and log['clips'] == {clip['id']: clip['sha256']}, 'wrong role, device or debug clip')
    chain = log['chains'][clip['id']]
    decisions = Decisions(50257)
    for token in chain['selected_ids']:
        _check(type(token) is int, 'invalid token')
        decisions.select(token)
    _check(len(decisions.positions) >= 2 and all(chain[k] == v for k, v in decisions.log().items()),
           'invalid advancing chain')
    for p in decisions.positions:
        key = str(p)
        before = log['parity_replays'][key]
        _check(log['captures']['plain']['nodes_by_position'][key] == 32 and before > 0
               and log['total_replays'][key] == before + (mode == 'graph32'), 'missing graph replay audit')
    return decisions.positions


def phases(db, names, positions, mode):
    """Expand the expected NVTX schedule into host operations and containment bounds."""
    regions = []
    for r in db.execute('SELECT * FROM NVTX_EVENTS ORDER BY start, end DESC'):
        label = r['text'] or names.get(r['textId'])
        if not label or label.split(':')[0] not in ('filter', 'select', 'decoder_step', 'layer_range'):
            continue
        tid = r['globalTid']
        _check(r['eventType'] == 59 and r['endGlobalTid'] in (None, 0, tid) and r['start'] < r['end']
               and type(tid) is int and tid & _TID_MASK and (tid >> 24) & _TID_MASK
               and (r['textId'] is None or names.get(r['textId']) == label), 'invalid NVTX range')
        regions.append((label, r['start'], r['end'], tid))
    _check(regions and len({r[3] for r in regions}) == 1, 'missing phases or multiple threads')
    tid = regions[0][3]
    it = iter(regions)

    def take(label, prev):
        region = next(it, None)
        _check(region and region[0] == label and prev <= region[1], f'misordered {label}')
        return region[1:3]

    work, prev = [], 0
    for d in range(len(positions)+1):
        if d:
            lo, prev = take(f'decoder_step:{d-1}', prev)
            if mode == 'graph32':
                work.append(('GRAPH', 'decoder', lo, prev))
            else:
                last = lo
                for first, count in GROUPS:
                    a, last = take(f'layer_range:{first}:{count}', last)
                    _check(last <= prev, 'layer outside decoder range')
                    work.append(('COOPERATIVE', 'decoder', a, last))
        lo, prev = take(f'filter:{d}', prev)
        work.append(('MEMCPY', 'filter', lo, prev))
        work.extend([('KERNEL', 'filter', lo, prev)] * (2 if not d else 1))
        lo, prev = take(f'select:{d}', prev)
        work.extend([('KERNEL', 'select', lo, prev), ('MEMCPY', 'select', lo, prev)])
    _check(next(it, None) is None, 'extra decoder or selection after termination')
    return tid, work


def submissions(db, tables, names, tid, work):
    """Attribute GPU work by process-scoped correlation, not overlap with a CPU range."""
    pid = tid & ~_TID_MASK
    sql = ' UNION ALL '.join(f'SELECT start,end,globalTid,correlationId,nameId,returnValue,eventClass FROM {_CUPTI}{t}'
                             for t in ('RUNTIME', 'DRIVER') if _CUPTI+t in tables)
    owners, actions, wrapped = {}, [], set()
    for a, b, thread, corr, key, rc, cls in db.execute(sql+' ORDER BY start,end DESC,eventClass'):
        if thread & ~_TID_MASK != pid:
            continue
        name = re.sub(r'(?:_(?:v\d+|ptsz|ptds))+$', '', names[key])
        _check(a <= b and rc == 0, 'failed CUDA API')
        # Nsight 2025.6 records a driver name lookup before some ATen
        # launches. This API cannot submit a kernel. Never give it ownership
        # of a GPU record: orphan activity still fails in the loop below.
        if name == 'cuKernelGetName':
            _check(cls == 1 and thread == tid and corr > 0, 'invalid driver metadata query')
            continue
        if name in _QUERIES:
            continue
        if name in ('cuProfilerStart', 'cudaProfilerStart') and b <= work[0][2]:
            continue
        if name in ('cuProfilerStop', 'cudaProfilerStop', 'cudaDeviceSynchronize') and a >= work[-1][3]:
            continue
        if name in ('cudaStreamSynchronize', 'cuStreamSynchronize'):
            _check(any(tag == 'select' and lo <= a <= b <= hi for _, tag, lo, hi in work),
                   'unexpected synchronization')
            continue
        kind = 'GRAPH' if name in ('cudaGraphLaunch', 'cuGraphLaunch') else _kind(name)
        _check(thread == tid and a < b and kind and corr > 0 and cls == int(not name.startswith('cuda')),
               f'unexpected or unscoped CUDA API: {name}')
        if cls == 1:
            _check(actions and len(actions) not in wrapped and actions[-1][0] == kind
                   and actions[-1][1] <= a < b <= actions[-1][2], 'unowned driver wrapper')
            wrapped.add(len(actions))
        else:
            _check(len(actions) < len(work), 'extra submission')
            expected, _, lo, hi = work[len(actions)]
            _check(kind == expected and lo <= a < b <= hi and (not actions or a >= actions[-1][2]),
                   f'unexpected submission: {name}, expected {expected}')
            actions.append((kind, a, b, []))
        _check(owners.setdefault(corr, len(actions)-1) == len(actions)-1, 'ambiguous correlation')
    _check(len(actions) == len(work), 'missing submission')
    for t in ('KERNEL', 'MEMCPY', 'MEMSET'):
        if _CUPTI+t in tables:
            for r in db.execute(f'SELECT * FROM {_CUPTI}{t} ORDER BY start'):
                if r['globalPid'] != pid:
                    continue
                _check(r['correlationId'] in owners, 'uncorrelated GPU activity')
                kind, _, _, records = actions[owners[r['correlationId']]]
                _check(t == ('MEMCPY' if kind == 'MEMCPY' else 'KERNEL'), 'unexpected GPU activity')
                records.append(r)
    return actions


def inventory(db, log, positions):
    version, tables = _schema(db)
    meta = dict(db.execute('SELECT name,value FROM META_DATA_EXPORT'))
    _check(version == '3.24.8' and meta['EXPORT_PRODUCT_VERSION'] == '2025.6.3.541', 'unverified profiler')
    _check(meta['EXPORT_PARAM_INPUT_FILE'] == log['mode']+'.nsys-rep'
           and meta['EXPORT_PARAM_OUTPUT_FILE'] == log['mode']+'.sqlite'
           and meta['EXPORT_PARAM_TABLES_TO_EXPORT'] == meta['EXPORT_PARAM_TIMES_TO_EXPORT'] == '',
           'wrong or filtered export')
    option = db.execute("SELECT value FROM META_DATA_CAPTURE WHERE name='CUDA_GRAPH_TRACE_OPTIONS:MODE'").fetchone()
    _check(option and option[0] == 'Node', 'require node-level graph tracing')
    names = _unique_keys(db.execute('SELECT id,value FROM StringIds').fetchall())
    tid, work = phases(db, names, positions, log['mode'])
    actions = submissions(db, tables, names, tid, work)
    active, counts = Counter(), Counter()
    endpoints, streams, graphs = set(), set(), []
    last, first = 0, None
    for (_, phase, _, _), (kind, _, _, rows) in zip(work, actions, strict=True):
        graph = kind == 'GRAPH'
        _check(len(rows) == (32 if graph else 1), f'wrong activity count for {kind}')
        if graph:
            gid = rows[0]['graphId']
            _check(gid and gid > 0 and gid not in graphs, 'missing or reused position graph')
            graphs.append(gid)
        for i, r in enumerate(rows):
            a, b = r['start'], r['end']
            _check(all(type(r[k]) is int and r[k] >= 0 for k in ('deviceId', 'contextId', 'streamId'))
                   and last <= a < b and r['streamId'] == rows[0]['streamId'], 'overlap, reorder or split stream')
            _check(all(r[k] in (None, 0) for k in ('parentGridId', 'isChild', 'greenContextId') if k in r.keys()),
                   'unexpected child or green context')
            first = a if first is None else first
            last = b
            endpoints.add((r['deviceId'], r['contextId']))
            if not graph:
                streams.add(r['streamId'])
            tag = phase + ('_copy' if kind == 'MEMCPY' else '_kernel')
            active[tag] += b-a
            counts[tag] += 1
            if graph:
                _check(r['graphId'] == gid and r['graphNodeId'] == (gid << 32) + i,
                       'wrong graph node identity or order')
            else:
                _check(not r['graphNodeId'] and ('graphId' not in r.keys() or not r['graphId']), 'unexpected graph')
            if kind == 'MEMCPY':
                _check((r['copyKind'], r['bytes']) == ((8, 4*51866) if phase == 'filter' else (2, 8)),
                       'wrong filter or stop copy')
                continue
            short, symbol = names[r['shortName']], names[r['demangledName']]
            if phase == 'decoder':
                _check(_scope(symbol) == 'transcription' and short.split('::')[-1] == 'wmk_decoder_range'
                       and r['launchType'] in ((1, 2) if graph else (2,))
                       and (r['gridX'], r['blockX']) == (log['plan']['grid'], log['plan']['threads'])
                       and all(r[k] == 1 for k in ('gridY', 'gridZ', 'blockY', 'blockZ')), 'wrong decoder kernel')
            else:
                base = _ADJACENT[phase]
                _check(short.split('::')[-1] == base and re.match(rf'(?:void )?at::native::{base}<', symbol)
                       and r['launchType'] == 1, 'wrong selection kernel')
    _check(len(endpoints) == len(streams) == 1, 'changed device, context or staging stream')
    if 'TARGET_INFO_GPU' in tables:
        devices = dict(db.execute('SELECT id,name FROM TARGET_INFO_GPU'))
        _check(devices[next(iter(endpoints))[0]] == log['device'], 'wrong GPU')
    return dict(schema=version, positions=positions, graph_ids=graphs, counts=counts,
                active_ns_by_kind=active, gpu_union_ns=sum(active.values()), gpu_span_ns=last-first)


def audit(stem, mode):
    log_path, db_path, raw = [stem.with_suffix(s) for s in ('.json', '.sqlite', '.nsys-rep')]
    log = json.loads(log_path.read_bytes(), object_pairs_hook=_unique_keys)
    positions = checked_log(log, mode)
    with closing(sqlite3.connect(db_path.resolve().as_uri()+'?mode=ro', uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute('PRAGMA trusted_schema=OFF')
        return dict(mode=mode, raw_sha256=_sha256(raw), sqlite_sha256=sha(db_path), log_sha256=sha(log_path),
                    **inventory(db, log, positions))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stem', type=Path, help='path ending in group8 or graph32 (no file extension)')
    path = parser.parse_args().stem
    print(json.dumps(audit(path, path.name), indent=2, allow_nan=False))
