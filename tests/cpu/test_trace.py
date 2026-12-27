"""Synthetic Nsight exports. No CUDA installation, device, or real transcription required."""

import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from wmk.trace import main, verify


PID = (1 << 48) | (23 << 24)  # include the VM bit: low 24 bits alone are not a process key
TID = PID + 42
R = "CUPTI_ACTIVITY_KIND_RUNTIME"
K = "CUPTI_ACTIVITY_KIND_KERNEL"
M = "CUPTI_ACTIVITY_KIND_MEMCPY"
Z = "CUPTI_ACTIVITY_KIND_MEMSET"
SYMBOL = "void wmk::wmk_decoder_range<(int)1280, (int)64>(wmk::Args, int, int)"
NAMES = ["cudaLaunchKernel_v7000", "cudaLaunchCooperativeKernel_ptsz_v9000", "cuLaunchCooperativeKernel",
         "wmk_decoder_range", SYMBOL, "index_elementwise_kernel", "reduce_kernel", "prefill",
         "cudaMemcpyAsync_v3020", "cudaMemsetAsync", "cublas_gemm",
         "void at::native::index_elementwise_kernel<128,4,lambda>(long,lambda)",
         "void at::native::reduce_kernel<512,1,ArgMax>(Op)"]


def capture(tmp_path, mode="full", *, launches=None, ids=(3, 4, 50257)):
    sqlite, log, raw = (tmp_path / n for n in ("trace.sqlite", "tokens.json", "trace.nsys-rep"))
    raw.write_bytes(b"synthetic capture, not hardware evidence")
    log.write_text(json.dumps(dict(mode=mode, revision="f" * 40, device="NVIDIA GeForce RTX 5090",
                                   binary_sha256="7" * 64, clip_sha256="a" * 64, nsys_version="2026.6",
                                   selected_ids=ids, input_ids=ids[:-1], positions=list(range(4, 3+len(ids))),
                                   stop_reason="eot" if ids[-1] == 50257 else "length")))
    gpu = "start, end, globalPid, correlationId, deviceId, contextId, streamId, graphNodeId"
    with closing(sqlite3.connect(sqlite)) as db:
        db.executescript(f"""
            CREATE TABLE META_DATA_EXPORT(name, value);
            INSERT INTO META_DATA_EXPORT VALUES ('EXPORT_SCHEMA_VERSION','3.31.4');
            CREATE TABLE ENUM_CUDA_KERNEL_LAUNCH_TYPE(id INTEGER PRIMARY KEY,name TEXT);
            INSERT INTO ENUM_CUDA_KERNEL_LAUNCH_TYPE VALUES (1,'CUDA_KERNEL_LAUNCH_TYPE_REGULAR'), (2,'CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE');
            CREATE TABLE StringIds(id INTEGER PRIMARY KEY, value TEXT);
            CREATE TABLE NVTX_EVENTS(start, end, eventType, text, textId, globalTid, endGlobalTid);
            CREATE TABLE {R}(start, end, globalTid, correlationId, nameId, returnValue, eventClass);
            CREATE TABLE {K}({gpu}, shortName, demangledName, launchType, graphId, parentGridId);
            CREATE TABLE {M}({gpu}, bytes, copyKind);
            CREATE TABLE {Z}({gpu}, bytes);
        """)
        db.executemany("INSERT INTO StringIds VALUES (?,?)", enumerate(NAMES, 1))
        phases = ["prefill", "filter:0", "select:0"]
        for i in range(len(ids) - 1):
            phases.extend([f"decoder_step:{i}", f"filter:{i+1}", f"select:{i+1}"])
        for index, label in enumerate(phases, 1):
            t = index * 1000
            # Prefill is a registered string; the other ranges carry inline text.
            text, key = (None, 8) if index == 1 else (label, None)
            db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,59,?,?,?,NULL)", (t, t+950, text, key, TID))
            step = label.startswith("decoder_step")
            coop = int(step and mode != "reference")
            expected = {"full": 1, "layerwise": 32, "reference": index // 3 + 1}[mode] if step else 1
            if coop:
                for j in range(expected):
                    a = t + 10 + 20*j
                    layer = f"layer_range:{j}:{32 // expected}"
                    db.execute("INSERT INTO NVTX_EVENTS VALUES (?,?,60,?,NULL,?,?)", (a, a+10, layer, TID, TID))
            # Only select has a host wait. The decoder executes entirely after its NVTX range.
            lag = 50 if label.startswith("select") else 960
            if label.startswith(("filter", "select")):
                corr, size, kind = (t+2, 4*51866, 8) if label.startswith("filter") else (t+22, 8, 2)
                db.execute(f"INSERT INTO {R} VALUES (?,?,?,?,9,0,0)", (corr, corr+6, TID, corr))
                db.execute(f"INSERT INTO {M} VALUES (?,?,?,?,0,1,7,NULL,?,?)",
                           (lag+corr, lag+corr+1, PID, corr, size, kind))
            count = launches if launches is not None and step else expected
            for j in range(count + (label == "filter:0")):
                corr = t + 12 + 20*j
                db.execute(f"INSERT INTO {R} VALUES (?,?,?,?,?,0,0)", (corr, corr+6, TID, corr, 1+coop))
                g = lag + corr
                short = 4 if coop else 6 if label.startswith("filter") else 7 if label.startswith("select") else 11
                demangled = {4: 5, 6: 12, 7: 13, 11: 11}[short]
                db.execute(f"INSERT INTO {K} VALUES (?,?,?,?,0,1,7,NULL,?,?,?,0,0)",
                           (g, g+1, PID, corr, short, demangled, 1+coop))
        db.commit()
    return sqlite, mode, log, raw


def edit(paths, sql):
    with closing(sqlite3.connect(paths[0])) as db:
        db.executescript(sql)


@pytest.mark.parametrize("mode,expected", [("full", 1), ("layerwise", 32), ("reference", [2, 3])])
def test_async_counts_and_checksums(tmp_path, mode, expected):
    paths = capture(tmp_path, mode)
    summary = verify(*paths)
    assert summary["status"] == "PASS" and summary["steps"] == 2
    assert summary["launches_per_step"] == expected
    assert summary["kernels"] == (5 if mode == "reference" else 2 * expected)
    assert summary["scope"] == "transcription"
    assert summary["raw_sha256"] == hashlib.sha256(paths[3].read_bytes()).hexdigest()
    assert summary["log_sha256"] == hashlib.sha256(paths[2].read_bytes()).hexdigest()
    assert summary["device_context_streams"] == [(0, 1, 7)]


def test_capped_after_two_selections_and_tiny_scope(tmp_path):
    paths = capture(tmp_path, ids=(3, 4))
    edit(paths, f"""
        UPDATE StringIds SET value=replace(value,'(int)1280, (int)64','64, 16') WHERE id=5;
        UPDATE {M} SET bytes=524 WHERE copyKind=8;
    """)
    result = verify(*paths)
    assert result["steps"] == result["kernels"] == 1
    assert result["scope"] == "fixture" and result["stop_reason"] == "length"


@pytest.mark.parametrize("corr", [4012, 999])
def test_one_nested_driver_wrapper_is_not_a_second_launch(tmp_path, corr):
    paths = capture(tmp_path)
    edit(paths, f"""
        INSERT INTO StringIds VALUES (50,'cudaStreamGetCaptureInfo_v2');
        INSERT INTO {R} VALUES (4001,4008,{TID},989,50,0,0);
        CREATE TABLE CUPTI_ACTIVITY_KIND_DRIVER AS SELECT * FROM {R} WHERE 0;
        INSERT INTO CUPTI_ACTIVITY_KIND_DRIVER VALUES (4013,4017,{TID},{corr},3,0,1);
        UPDATE {K} SET correlationId={corr} WHERE correlationId=4012;
    """)
    assert verify(*paths)["kernels"] == 2


def test_process_scope_and_warmup(tmp_path):
    paths = capture(tmp_path)
    edit(paths, f"""
        UPDATE META_DATA_EXPORT SET value='3.23.2';
        INSERT INTO NVTX_EVENTS VALUES (0,10,59,'layer_range:0:32',NULL,{TID},NULL);
        INSERT INTO {R} VALUES (4012,4018,{TID+2**48},4012,2,0,0), (1,6,{TID},1,2,0,0);
        INSERT INTO {K} VALUES (31,44,{PID+2**48},4012,1,9,8,0,4,5,1,0,0),
                               (25,58,{PID},1,1,7,9,0,4,5,1,0,0);
        DROP TABLE {Z};
    """)
    assert verify(*paths)["schema_version"] == "3.23.2"


def test_reference_copies_on_another_stream_are_diagnostic(tmp_path):
    paths = capture(tmp_path, "reference")
    edit(paths, f"""
        CREATE TABLE TARGET_INFO_GPU AS SELECT 0 AS id,'NVIDIA GeForce RTX 5090' AS name;
        INSERT INTO {R} VALUES (4042,4048,{TID},4042,9,0,0);
        INSERT INTO {M} VALUES (6001,6002,{PID},4042,0,1,9,0,32,8);
    """)
    summary = verify(*paths)
    assert summary["device_context_streams"] == [(0, 1, 7), (0, 1, 9)]
    assert summary["auxiliary_counts"]["decoder_step_memcpy"] == 1
    assert summary["kernels"] == 5


@pytest.mark.parametrize("mode,n", [("full", 2), ("layerwise", 31), ("layerwise", 33)])
def test_bad_counts(tmp_path, mode, n):
    with pytest.raises(ValueError, match="wrong launch count"):
        verify(*capture(tmp_path, mode, launches=n))


@pytest.mark.parametrize("original,claimed", [("layerwise", "full"), ("full", "layerwise"), ("full", "reference")])
def test_wrong_mode_even_with_relabeled_log(tmp_path, original, claimed):
    db, _, log, raw = capture(tmp_path, original)
    with pytest.raises(ValueError, match="wrong mode"):
        verify(db, claimed, log, raw)
    log.write_text(json.dumps(dict(json.loads(log.read_text()), mode=claimed)))
    with pytest.raises(ValueError, match="layer range"):
        verify(db, claimed, log, raw)


def test_layer_order_is_not_just_a_total(tmp_path):
    paths = capture(tmp_path, "layerwise")
    edit(paths, "UPDATE NVTX_EVENTS SET text='layer_range:1:1' WHERE text='layer_range:2:1'")
    with pytest.raises(ValueError, match="layer schedule"):
        verify(*paths)


@pytest.mark.parametrize("sql,match", [
    ("DELETE FROM NVTX_EVENTS WHERE text='decoder_step:1'", "NVTX phases"),
    ("UPDATE NVTX_EVENTS SET text='decoder_step:0' WHERE text='decoder_step:1'", "NVTX phases"),
    ("UPDATE NVTX_EVENTS SET end=NULL WHERE text='filter:1'", "unclosed"),
    ("UPDATE NVTX_EVENTS SET textId=1 WHERE text='filter:1'", "ambiguous NVTX"),
    ("UPDATE NVTX_EVENTS SET endGlobalTid=globalTid+1 WHERE text='decoder_step:1'", "thread-local"),
    ("CREATE TABLE TARGET_INFO_GPU AS SELECT 0 AS id,'Other device' AS name", "device mismatch"),
    ("UPDATE NVTX_EVENTS SET end=4014 WHERE start=4010", "launch not in"),
    (f"UPDATE {R} SET globalTid=globalTid+1 WHERE correlationId=4012", "unscoped"),
    (f"UPDATE {R} SET start=3952,end=3958 WHERE correlationId=4012", "unscoped"),
    (f"UPDATE {R} SET returnValue=1 WHERE correlationId=4012", "failed"),
    (f"UPDATE {R} SET correlationId=4012 WHERE correlationId=7012", "ambiguous"),
    (f"UPDATE {R} SET nameId=1 WHERE correlationId=4012", "unexpected"),
    (f"UPDATE {R} SET eventClass=1 WHERE correlationId=4012", "API class"),
    (f"INSERT INTO {R} VALUES (4013,4017,{TID},500,2,0,0)", "ambiguous wrappers"),
    (f"INSERT INTO {R} VALUES (99,105,{TID},4012,1,0,0)", "ambiguous API correlation"),
    (f"INSERT INTO {R} VALUES (4022,4028,{TID},4022,9,0,0); INSERT INTO {M} VALUES (10,20,{PID},4022,0,1,7,0,4,8)", "Memcpy"),
    (f"INSERT INTO {R} VALUES (4022,4028,{TID},4022,10,0,0)", "Memset"),
    (f"UPDATE {M} SET bytes=4 WHERE copyKind=2", "unexpected memory"),
    (f"UPDATE {M} SET copyKind=1 WHERE copyKind=8", "unexpected memory"),
    (f"DELETE FROM {K} WHERE correlationId=2032; DELETE FROM {R} WHERE correlationId=2032", "unexpected work"),
    (f"INSERT INTO {Z} VALUES (10,20,{PID},4012,0,1,7,0,4)", "extra MEMSET"),
    (f"INSERT INTO {M} VALUES (10,20,{PID},444,0,1,8,0,8,2)", "orphan"),
    (f"DELETE FROM {R} WHERE correlationId=4012", "orphan"),
    (f"DELETE FROM {K} WHERE correlationId=4012", "missing GPU"),
    (f"INSERT INTO {K} SELECT * FROM {K} WHERE correlationId=4012", "extra KERNEL"),
    ("DROP TABLE ENUM_CUDA_KERNEL_LAUNCH_TYPE", "missing launch type"),
    ("UPDATE ENUM_CUDA_KERNEL_LAUNCH_TYPE SET name='OTHER' WHERE id=2", "unknown launch type"),
    (f"UPDATE {K} SET launchType=1 WHERE correlationId=4012", "not a direct"),
    (f"UPDATE {K} SET launchType=0 WHERE correlationId=4012", "not a direct"),
    (f"UPDATE {K} SET graphNodeId=12 WHERE correlationId=4012", "graphNodeId"),
    (f"UPDATE {K} SET parentGridId=9 WHERE correlationId=4012", "parentGridId"),
    (f"UPDATE {K} SET streamId=9 WHERE correlationId=5012", "stream"),
    (f"UPDATE {K} SET contextId=2 WHERE correlationId=4012", "context"),
    (f"UPDATE {K} SET shortName=11 WHERE correlationId=5012", "unexpected filter"),
    (f"UPDATE {K} SET globalPid=NULL WHERE correlationId=4012", "process"),
    (f"UPDATE {K} SET start=1,end=2 WHERE correlationId=7012", "out-of-order"),
    ("UPDATE StringIds SET value='cudaGraphLaunch_v10000' WHERE id=2", "graph"),
    ("UPDATE StringIds SET value='cudaLaunchKernelExC_v11060' WHERE id=2", "unexpected"),
    ("UPDATE StringIds SET value='void fake::wmk_decoder_range<1280,64>()' WHERE id=5", "symbol"),
    ("UPDATE StringIds SET value='void wmk::wmk_decoder_range<99,1>()' WHERE id=5", "symbol"),
    ("CREATE TABLE CUPTI_ACTIVITY_KIND_GRAPH_TRACE AS SELECT 1", "GRAPH_TRACE"),
    ("CREATE TABLE CUPTI_ACTIVITY_KIND_CDP_KERNEL AS SELECT 1", "CDP_KERNEL"),
    ("CREATE TABLE DIAGNOSTIC_EVENT AS SELECT 'Dropped events' AS text", "trace loss"),
    ("UPDATE META_DATA_EXPORT SET value='3.99.0'", "schema"),
    (f"ALTER TABLE {K} DROP COLUMN streamId", "schema"),
    (f"DELETE FROM {K}", "stream|missing"),
])
def test_bad_evidence(tmp_path, sql, match):
    paths = capture(tmp_path)
    edit(paths, sql)
    with pytest.raises(ValueError, match=match):
        verify(*paths)


@pytest.mark.parametrize("bad", [dict(selected_ids=[50257]), dict(stop_reason="length"),
                                 dict(input_ids=[3, 50257]), dict(positions=[5, 6]), dict(binary_sha256=""),
                                 dict(steps=3), dict(nsys_version="unavailable"), dict(synthetic=True),
                                 dict(selected_ids=[3, 50257, 4], input_ids=[3, 50257], stop_reason="length")])
def test_invalid_token_log(tmp_path, bad):
    paths = capture(tmp_path)
    paths[2].write_text(json.dumps({**json.loads(paths[2].read_text()), **bad}))
    with pytest.raises(ValueError):
        verify(*paths)


def test_cli_overwrites_stale_pass_on_failure(tmp_path):
    db, mode, log, raw = capture(tmp_path)
    out = tmp_path / "summary.json"
    argv = ["--sqlite", str(db), "--mode", mode, "--raw", str(raw), "--log", str(log), "--out", str(out)]
    main(argv)
    assert json.loads(out.read_text())["status"] == "PASS"
    original = log.read_text()
    log.write_text('{"mode":"reference",' + original[1:])
    with pytest.raises(SystemExit) as exc:
        main(argv)
    failure = json.loads(out.read_text())
    assert exc.value.code != 0 and failure["status"] == "FAIL" and "duplicate" in failure["error"]
    assert failure["raw_sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    log.write_text(original)
    raw.write_bytes(b"")
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code != 0 and "empty" in json.loads(out.read_text())["error"]


def test_prefill_zero_bytes_require_matching_cupti_and_do_not_excuse_steps(tmp_path):
    paths = capture(tmp_path)
    edit(paths,f'INSERT INTO {R} VALUES (1030,1031,{TID},1030,10,0,0)')
    with pytest.raises(ValueError,match='matching prefill'):
        verify(*paths)
    log=json.loads(paths[2].read_text())
    audit={k:log[k] for k in ('binary_sha256','revision','clip_sha256','device')}
    log['prefill_audit']=dict(**audit,method='cupti-enter-v1',audit_sha256='a'*64,repeats=2,pattern='K0')
    paths[2].write_text(json.dumps(log))
    assert verify(*paths)['auxiliary_counts']['audited_prefill_zero_byte_memset_calls']==1
    for k,v in [('pattern','0K'),('pattern','KS'),('repeats',1),('device','wrong')]:
        paths[2].write_text(json.dumps(dict(log,prefill_audit={**log['prefill_audit'],k:v})))
        with pytest.raises(ValueError): verify(*paths)
    paths[2].write_text(json.dumps(log))
    edit(paths,f'INSERT INTO {R} VALUES (4030,4031,{TID},4030,10,0,0)')
    with pytest.raises(ValueError,match='unexpected cudaMemsetAsync'): verify(*paths)


def test_prefill_can_overlap_only_itself(tmp_path):
    paths = capture(tmp_path)
    edit(paths, f'''INSERT INTO {R} VALUES (1030,1031,{TID},1030,1,0,0);
                   UPDATE {K} SET end=2000 WHERE correlationId=1012;
                   INSERT INTO {K} VALUES (1980,1990,{PID},1030,0,1,7,NULL,11,11,1,0,0);''')
    assert verify(*paths)['auxiliary_counts']['prefill_overlapping_intervals']==1
    edit(paths, f'UPDATE {K} SET end=3000 WHERE correlationId=1012')
    with pytest.raises(ValueError,match='out-of-order'): verify(*paths)
