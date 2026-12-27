"""Synthetic, isolated SQLite fixtures for the new controls, never physical evidence."""
from contextlib import closing
import json
import sqlite3

import pytest

from bench.schedule_controls_trace import audit
from wmk.contract import ROOT, SPEC, read_json


TID = (37 << 24) + 7
PID = 37 << 24
K = 'CUPTI_ACTIVITY_KIND_KERNEL'
R = 'CUPTI_ACTIVITY_KIND_RUNTIME'
M = 'CUPTI_ACTIVITY_KIND_MEMCPY'


def fixture(tmp_path, mode):
    stem = tmp_path/mode
    stem.with_suffix('.nsys-rep').write_text('synthetic test only')
    clip = next(c for c in read_json(ROOT/'manifests/audio.json')['clips'] if c['split'] == 'debug')
    ids = [7, 11, 50257]
    count = 2 if mode == 'graph32' else 1
    log = dict(task='trace', mode=mode, status='PASS', qualified=False, device=SPEC['device'], role='release',
               clips={clip['id']: clip['sha256']}, plan=dict(grid=10, threads=256),
               captures={'plain': {'nodes_by_position': {4: 32, 5: 32}}},
               parity_replays={4: 1, 5: 1}, total_replays={4: count, 5: count},
               chains={clip['id']: dict(positions=[4, 5], input_ids=ids[:-1], selected_ids=ids,
                                       steps=2, decisions=3, stop_reason='eot')})
    stem.with_suffix('.json').write_text(json.dumps(log))
    gpu = 'start, end, globalPid, correlationId, deviceId, contextId, streamId, graphNodeId, graphId'
    with closing(sqlite3.connect(stem.with_suffix('.sqlite'))) as db:
        db.executescript(f"""
        CREATE TABLE META_DATA_EXPORT(name,value);
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.24.8'),('EXPORT_PRODUCT_VERSION','2025.6.3.541');
        INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_PARAM_INPUT_FILE','{mode}.nsys-rep'),('EXPORT_PARAM_OUTPUT_FILE','{mode}.sqlite'),
            ('EXPORT_PARAM_TABLES_TO_EXPORT',''),('EXPORT_PARAM_TIMES_TO_EXPORT','');
        CREATE TABLE META_DATA_CAPTURE(name,value);
        INSERT INTO META_DATA_CAPTURE VALUES ('CUDA_GRAPH_TRACE_OPTIONS:MODE','Node');
        CREATE TABLE ENUM_CUDA_KERNEL_LAUNCH_TYPE(id,name);
        INSERT INTO ENUM_CUDA_KERNEL_LAUNCH_TYPE VALUES (1,'CUDA_KERNEL_LAUNCH_TYPE_REGULAR'),(2,'CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE');
        CREATE TABLE StringIds(id,value);
        CREATE TABLE NVTX_EVENTS(start,end,eventType,text,textId,globalTid,endGlobalTid);
        CREATE TABLE {R}(start,end,globalTid,correlationId,nameId,returnValue,eventClass);
        CREATE TABLE {K}({gpu},shortName,demangledName,launchType,gridX,gridY,gridZ,blockX,blockY,blockZ);
        CREATE TABLE {M}({gpu},bytes,copyKind);
        """)
        names = ['cudaGraphLaunch_v10000', 'cudaLaunchCooperativeKernel_v9000', 'cudaMemcpyAsync',
                 'cudaLaunchKernel', 'wmk_decoder_range', 'void wmk::wmk_decoder_range<1280,64>(wmk::Args,int,int)',
                 'index_elementwise_kernel', 'void at::native::index_elementwise_kernel<...>()',
                 'reduce_kernel', 'void at::native::reduce_kernel<...>()']
        db.executemany('INSERT INTO StringIds VALUES (?,?)', enumerate(names, 1))

        def region(t, label, span=900):
            db.execute('INSERT INTO NVTX_EVENTS VALUES (?,?,59,?,NULL,?,NULL)', (t, t+span, label, TID))

        def work(t, api, name, gid=0):
            db.execute(f'INSERT INTO {R} VALUES (?,?,?,?,?,0,0)', (t, t+2, TID, t, api))
            if api == 3:
                size, kind = (207464, 8) if name == 7 else (8, 2)
                db.execute(f'INSERT INTO {M} VALUES (?,?,?,?,0,1,7,0,0,?,?)', (t+3, t+4, PID, t, size, kind))
            else:
                for i in range(32 if gid else 1):
                    # The later nodes finish after the host decoder_step range.
                    g = t+10+4*i
                    db.execute(f'INSERT INTO {K} VALUES (?,?,?,?,0,1,?,?,?,?,?,?,10,1,1,256,1,1)',
                               (g, g+1, PID, t, 7+gid, (gid << 32)+i if gid else 0, gid,
                                name, name+1, 2 if api == 2 else 1))
        for d in range(3):
            t = 1000 + d*3000
            if d:
                region(t-1000, f'decoder_step:{d-1}')
                if mode == 'group8':
                    for j in range(4):
                        a = t-900+j*100
                        region(a, f'layer_range:{j*8}:8', 90)
                        work(a+1, 2, 5)
                else:
                    work(t-110, 1, 5, d)
            region(t, f'filter:{d}')
            work(t+100, 3, 7)
            work(t+200, 4, 7)
            if d == 0:
                work(t+300, 4, 7)
            region(t+1000, f'select:{d}')
            work(t+1100, 4, 9)
            work(t+1200, 3, 9)
        db.commit()
    return stem


def test_kernel_name_query_cannot_own_work(tmp_path):
    stem = fixture(tmp_path, 'group8')
    with closing(sqlite3.connect(stem.with_suffix('.sqlite'))) as db:
        db.execute("INSERT INTO StringIds VALUES(11, 'cuKernelGetName')")
        db.execute(f'INSERT INTO {R} VALUES (1170,1171,?,88,11,0,1)', (TID,))
        db.commit()
    assert audit(stem, 'group8')['counts']['decoder_kernel'] == 8
    with closing(sqlite3.connect(stem.with_suffix('.sqlite'))) as db:
        db.execute(f'UPDATE {K} SET correlationId=88 WHERE correlationId=1200')
        db.commit()
    with pytest.raises(ValueError, match='uncorrelated'):
        audit(stem, 'group8')


@pytest.mark.parametrize('mode,n', [('graph32', 64), ('group8', 8)])
def test_inventory_counts_physical_kernels_and_both_copies(tmp_path, mode, n):
    result = audit(fixture(tmp_path, mode), mode)
    assert result['counts'] == dict(filter_copy=3, select_copy=3, filter_kernel=4, select_kernel=3, decoder_kernel=n)
    assert result['positions'] == [4, 5]
    assert result['gpu_union_ns'] == n + 13 < result['gpu_span_ns']
    assert result['graph_ids'] == ([1, 2] if mode == 'graph32' else [])


@pytest.mark.parametrize('sql', [
    f'DELETE FROM {K} WHERE graphNodeId=(1<<32)+1',
    f'UPDATE {K} SET graphId=0 WHERE graphId=1',
    f'UPDATE {K} SET graphNodeId=graphNodeId-1 WHERE graphId=1',
    f'UPDATE {K} SET graphId=1,graphNodeId=graphNodeId-(1<<32) WHERE graphId=2',
    f'UPDATE {K} SET streamId=100 WHERE graphNodeId=(1<<32)+11',
    f'UPDATE {K} SET gridX=9 WHERE graphId=1',
    f'UPDATE {K} SET shortName=9 WHERE graphId=1',
    f'UPDATE {K} SET start=1 WHERE graphId=2',
    f'UPDATE {R} SET nameId=2 WHERE nameId=1',
    f'UPDATE {R} SET globalTid=globalTid+1 WHERE nameId=1',
    f'UPDATE {R} SET returnValue=1 WHERE nameId=1',
    f'INSERT INTO {M} SELECT * FROM {M} LIMIT 1',
    f'UPDATE {M} SET bytes=4 WHERE copyKind=2',
    "UPDATE META_DATA_CAPTURE SET value='Graph'",
    "UPDATE META_DATA_EXPORT SET value='other.nsys-rep' WHERE name='EXPORT_PARAM_INPUT_FILE'",
    "UPDATE META_DATA_EXPORT SET value='subset' WHERE name='EXPORT_PARAM_TIMES_TO_EXPORT'",
    f'UPDATE {K} SET contextId=NULL WHERE graphId=2',
    "CREATE TABLE DIAGNOSTIC_EVENT AS SELECT 'Dropped events' AS text",
    "UPDATE NVTX_EVENTS SET text='decoder_step:7' WHERE text='decoder_step:0'",
    "DELETE FROM NVTX_EVENTS WHERE text='select:2'",
])
def test_bad_graph_node_or_extra_work_aborts(tmp_path, sql):
    stem = fixture(tmp_path, 'graph32')
    with closing(sqlite3.connect(stem.with_suffix('.sqlite'))) as db:
        db.executescript(sql)
    with pytest.raises(ValueError):
        audit(stem, 'graph32')


def test_role_label_must_match_device(tmp_path):
    stem = fixture(tmp_path, 'graph32')
    path = stem.with_suffix('.json')
    log = read_json(path)
    log['role'] = 'development'
    path.write_text(json.dumps(log))
    with pytest.raises(ValueError, match='role'):
        audit(stem, 'graph32')
    log['device'] = 'NVIDIA RTX PRO 6000 Blackwell Server Edition'
    path.write_text(json.dumps(log))
    assert audit(stem, 'graph32')['graph_ids'] == [1, 2]


def test_stale_control_log_and_relabelled_launches(tmp_path):
    stem = fixture(tmp_path, 'group8')
    path = stem.with_suffix('.json')
    log = read_json(path)
    log['total_replays']['4'] += 1
    path.write_text(json.dumps(log))
    with pytest.raises(ValueError, match='replay audit'):
        audit(stem, 'group8')
    log['total_replays']['4'] -= 1
    path.write_text(json.dumps(log))
    with closing(sqlite3.connect(stem.with_suffix('.sqlite'))) as db:
        db.executescript("UPDATE NVTX_EVENTS SET text='layer_range:0:8' WHERE text='layer_range:16:8'")
    with pytest.raises(ValueError, match='misordered'):
        audit(stem, 'group8')
