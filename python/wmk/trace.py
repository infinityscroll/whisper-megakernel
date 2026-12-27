"""Check one Nsight Systems SQLite export against the wrapper's token log."""

import argparse
import hashlib
import json
import re
import sqlite3
from bisect import bisect_right
from collections import Counter
from contextlib import closing, suppress
from dataclasses import dataclass, field
from pathlib import Path


_CUPTI = "CUPTI_ACTIVITY_KIND_"
_TID_MASK = (1 << 24) - 1
_SCHEDULE = {"full": [(0, 32)], "layerwise": [(i, 1) for i in range(32)], "reference": []}
_IDENTITY = ("revision", "binary_sha256", "device", "clip_sha256", "nsys_version")
_DECODER = re.compile(
    r"(?:void\s+)?wmk::wmk_decoder_range<\s*(?:\(int\)\s*)?(\d+),\s*(?:\(int\)\s*)?(\d+)\s*>\s*\(.*\)"
)
# Only side-effect-free queries besides the direct cooperative launch in a step.
_QUERIES = {
    "cudaGetDevice", "cudaDeviceGetAttribute", "cudaGetLastError", "cudaPeekAtLastError",
    "cudaStreamIsCapturing", "cuStreamIsCapturing", "cudaStreamGetCaptureInfo", "cuStreamGetCaptureInfo",
    "cudaFuncGetAttributes", "cuCtxGetCurrent", "cuCtxGetDevice",
    "cudaOccupancyMaxActiveBlocksPerMultiprocessor",
}
# The wrapper uses torch.index_fill_ and torch.argmax in these two phases.
_ADJACENT = {"filter": "index_elementwise_kernel", "select": "reduce_kernel"}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _steps(log, mode):
    _check(isinstance(log, dict) and log.get("mode") == mode and mode in _SCHEDULE, "wrong mode")
    for name in _IDENTITY:
        value = log.get(name)
        _check(isinstance(value, str) and value.strip(), f"missing {name}")
        if name.endswith("_sha256"):
            _check(re.fullmatch(r"[0-9a-fA-F]{64}", value), f"invalid {name}")
    _check(re.fullmatch(r"[0-9a-fA-F]{40}", log["revision"]), "expected a full git revision")
    _check(re.search(r"\b202[56]\.\d+", log["nsys_version"]), "unsupported Nsight Systems version")
    for key in ("selected_ids", "input_ids", "positions"):
        _check(isinstance(log.get(key), list) and all(type(x) is int for x in log[key]), f"invalid {key}")
    ids = log["selected_ids"]
    _check(2 <= len(ids) <= 224 and all(0 <= i < 51866 for i in ids), "need 2..224 selections")
    _check(log["input_ids"] == ids[:-1] and 50257 not in ids[:-1], "bad feedback or early EOT")
    _check(log["positions"] == list(range(4, 3 + len(ids))), "bad positions")
    _check(log.get("stop_reason") == ("eot" if ids[-1] == 50257 else "length"), "bad stop reason")
    for key, expected in (("decisions", len(ids)), ("steps", len(ids) - 1), ("scalar_stop_checks", len(ids))):
        if key in log:
            _check(type(log[key]) is int and log[key] == expected, f"inconsistent {key}")
    return len(ids) - 1


def _schema(db):
    tables = {name for name, in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    required = {"META_DATA_EXPORT", "StringIds", "NVTX_EVENTS", _CUPTI + "RUNTIME", _CUPTI + "KERNEL"}
    _check(required <= tables, f"missing tables: {sorted(required - tables)}")
    _check('ENUM_CUDA_KERNEL_LAUNCH_TYPE' in tables, 'missing launch type enum')
    labels = dict(db.execute('SELECT id,name FROM ENUM_CUDA_KERNEL_LAUNCH_TYPE'))
    _check(labels.get(1)=='CUDA_KERNEL_LAUNCH_TYPE_REGULAR' and
           labels.get(2)=='CUDA_KERNEL_LAUNCH_TYPE_COOPERATIVE_SINGLE_DEVICE', 'unknown launch type enum')
    versions = db.execute("SELECT value FROM META_DATA_EXPORT WHERE name='EXPORT_SCHEMA_VERSION'").fetchall()
    _check(len(versions) == 1, "missing/ambiguous schema version")
    version = versions[0][0]
    _check(re.fullmatch(r"3\.(?:1[89]|2[0-9]|3[01])\.\d+", str(version)), f"unknown schema: {version}")
    columns = {
        "StringIds": "id value",
        "NVTX_EVENTS": "eventType text textId start end globalTid endGlobalTid",
    }
    api = "start end globalTid correlationId nameId returnValue eventClass"
    gpu = "start end globalPid correlationId deviceId contextId streamId graphNodeId"
    for kind, fields in {
        "RUNTIME": api, "DRIVER": api, "KERNEL": gpu + " demangledName shortName launchType",
        "MEMCPY": gpu + " bytes copyKind", "MEMSET": gpu + " bytes",
    }.items():
        if _CUPTI + kind in tables:  # the default export creates tables lazily
            columns[_CUPTI + kind] = fields
    for table, fields in columns.items():
        actual = {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}
        _check(set(fields.split()) <= actual, f"incomplete schema: {table}")
    # Never silently skip a second source of GPU work (e.g. graph or CDP records).
    info = {_CUPTI + k for k in ("SYNCHRONIZATION", "CUDA_EVENT", "OVERHEAD", "JIT")}
    for table in tables - columns.keys() - info:
        if table.startswith((_CUPTI, "CUDA_GRAPH_")):
            quoted = table.replace('"', '""')
            _check(not db.execute(f'SELECT 1 FROM "{quoted}" LIMIT 1').fetchone(), f"unsupported {table}")
    if "DIAGNOSTIC_EVENT" in tables:
        for text, in db.execute("SELECT text FROM DIAGNOSTIC_EVENT"):
            _check(isinstance(text, str) and not re.search(r"dropped|lost|truncat|incomplete|overflow", text, re.I),
                   "possible trace loss in DIAGNOSTIC_EVENT")
    return version, tables


@dataclass(slots=True)
class Range:
    label: str
    start: int
    end: int
    tid: int
    layers: list = field(default_factory=list)
    calls: list = field(default_factory=list)

    def contains(self, other):
        return self.start <= other.start and other.end <= self.end


def _ranges(db, strings, steps, mode):
    top, layers = [], []
    for row in db.execute("SELECT * FROM NVTX_EVENTS ORDER BY start, end DESC"):
        registered = strings.get(row["textId"])
        label = row["text"] or registered
        if row["eventType"] in (59, 60) and row["textId"] is not None:
            _check(registered is not None and registered == label, "unresolved or ambiguous NVTX label")
        _check(label is None or isinstance(label, str), "invalid NVTX text")
        if not label or label.split(":")[0] not in {"prefill", "decoder_step", "filter", "select", "layer_range"}:
            continue
        tid = row["globalTid"]
        # Push/pop is thread-local by definition. Start/end needs an explicit endpoint.
        local = (row["eventType"] == 59 and row["endGlobalTid"] in (None, 0, tid)) or (
            row["eventType"] == 60 and row["endGlobalTid"] == tid)
        _check(local and type(tid) is int and tid & _TID_MASK and (tid >> 24) & _TID_MASK,
               f"not a thread-local NVTX range: {label}")
        start, end = row["start"], row["end"]
        _check(type(start) is type(end) is int and start < end, f"unclosed or empty {label}")
        (layers if label.startswith("layer_range") else top).append(Range(label, start, end, tid))
    expected = ["prefill", "filter:0", "select:0"]
    for i in range(steps):
        expected.extend([f"decoder_step:{i}", f"filter:{i+1}", f"select:{i+1}"])
    _check([p.label for p in top] == expected, "missing, duplicate or misordered NVTX phases")
    # A warmup outside the marked pass may also enter the instrumented C++ binding.
    layers = [p for p in layers if p.end > top[0].start and p.start < top[-1].end]
    threads = {p.tid for p in top + layers}
    _check(len(threads) == 1 and all(a.end <= b.start for a, b in zip(top, top[1:])),
           "overlapping or cross-thread NVTX phases")
    schedule = _SCHEDULE[mode]
    _check(len(layers) == steps * len(schedule), "wrong layer range count for mode")
    for i, phase in enumerate(top[3::3]):
        phase.layers = layers[i * len(schedule):(i+1) * len(schedule)]
        previous = phase.start
        for layer, (first, count) in zip(phase.layers, schedule, strict=True):
            _check(layer.label == f"layer_range:{first}:{count}" and phase.contains(layer)
                   and previous <= layer.start, f"wrong layer schedule in {phase.label}")
            previous = layer.end
    return threads.pop(), top


@dataclass(slots=True)
class Call:
    name: str
    start: int
    end: int
    kind: str
    phase: Range
    wrapped: bool = False
    gpu: tuple | None = None


def _kind(name):
    if name in ("cudaLaunchCooperativeKernel", "cuLaunchCooperativeKernel"):
        return "COOPERATIVE"
    if name in ("cudaLaunchKernel", "cuLaunchKernel", "cuLaunchKernelEx", "cudaLaunchKernelExC"):
        return "KERNEL"
    if name.startswith(("cudaMemcpy", "cuMemcpy")):
        return "MEMCPY"
    if name.startswith(("cudaMemset", "cuMemset")):
        return "MEMSET"
    return None


def _submissions(db, tables, strings, tid, phases, mode):
    """Map each process-scoped correlation ID to its host submission, not a GPU time bin."""
    pid = tid & ~_TID_MASK
    starts = [p.start for p in phases]
    by_id, outside, nonwork = {}, set(), set()
    query = " UNION ALL ".join(
        f"SELECT start,end,globalTid,correlationId,nameId,returnValue,eventClass FROM {_CUPTI}{kind}"
        for kind in ("RUNTIME", "DRIVER") if _CUPTI + kind in tables
    )
    for r in db.execute(query + " ORDER BY start, end DESC, eventClass"):
        start, end, thread, corr, name_id, result, api_class = r
        _check(type(thread) is int, "missing API thread")
        if thread & ~_TID_MASK != pid:
            continue
        _check(type(start) is type(end) is int and start <= end, "invalid API interval")
        if end <= phases[0].start or start >= phases[-1].end:
            outside.add(corr)
            continue
        _check(name_id in strings, "unresolved API name")
        name = re.sub(r"(?:_(?:v\d+|ptsz|ptds))+$", "", strings[name_id])
        kind = _kind(name)
        if name not in _QUERIES:
            _check("Graph" not in name and "Capture" not in name and (kind or "Launch" not in name),
                   f"graph/unsupported launch: {name}")
        phase = phases[bisect_right(starts, start) - 1]
        if mode != "reference" and phase.label.startswith("decoder_step") and start < phase.end:
            _check(kind == "COOPERATIVE" or name in _QUERIES, f"unexpected {name} in {phase.label}")
            _check(result == 0, f"failed {name} in {phase.label}")
        if not kind:
            nonwork.add(corr)
            continue
        _check(api_class == (0 if name.startswith("cuda") else 1), f"wrong API class for {name}")
        _check(thread == tid and phase.start <= start < end <= phase.end, f"unscoped or moved {name}")
        _check(type(corr) is int and corr > 0 and result == 0, f"invalid or failed {name}")
        call = Call(name, start, end, kind, phase)
        if phase.calls and start < phase.calls[-1].end:
            # The driver and runtime can both describe one submission with distinct IDs.
            outer = phase.calls[-1]
            _check(outer.name.startswith("cuda") and not name.startswith("cuda") and not outer.wrapped
                   and end <= outer.end and kind == outer.kind, f"ambiguous wrappers: {name}")
            call = outer
            call.wrapped = True
        else:
            phase.calls.append(call)
        _check(corr not in by_id or by_id[corr] is call, f"ambiguous correlation {corr}")
        by_id[corr] = call
    _check(outside.isdisjoint(by_id) and nonwork.isdisjoint(by_id), "ambiguous API correlation")
    return by_id, outside


def _scope(symbol):
    match = _DECODER.fullmatch(symbol)
    shape = tuple(map(int, match.groups())) if match else None
    _check(shape in {(1280, 64), (64, 16), (64, 64)}, f"unexpected decoder symbol: {symbol}")
    return "transcription" if shape == (1280, 64) else "fixture"


def _activities(db, tables, strings, pid, by_id, outside, mode):
    streams = set()
    decoder, scope = None, "transcription"
    # Resolve the decoder specialization before validating the vocabulary copy size.
    for kind in ("KERNEL", "MEMCPY", "MEMSET"):
        table = _CUPTI + kind
        if table not in tables:
            continue
        rows = db.execute(f"SELECT * FROM {table}")
        indicators = {col[0] for col in rows.description} & {
            "graphNodeId", "graphId", "sourceGraphNodeId", "sourceGraphId", "parentGridId",
            "isChild", "isProgrammaticDependentLaunch", "greenContextId",
        }
        for row in rows:
            proc, corr = row["globalPid"], row["correlationId"]
            _check(type(proc) is int and not proc & _TID_MASK, "missing/invalid GPU process")
            if proc != pid:
                continue
            _check(type(corr) is int and corr > 0, "missing GPU correlation")
            if corr in outside:
                continue
            call = by_id.get(corr)
            _check(call and call.gpu is None, f"orphan or extra {kind}: correlation {corr}")
            _check(call.kind == kind or (call.kind, kind) == ("COOPERATIVE", "KERNEL"),
                   f"unexpected {kind} for {call.name}")
            start, end = row["start"], row["end"]
            _check(type(start) is type(end) is int and start < end, "bad GPU interval")
            call.gpu = start, end
            stream = tuple(row[k] for k in ("deviceId", "contextId", "streamId"))
            _check(all(type(v) is int and v >= 0 for v in stream), "incomplete GPU context")
            streams.add(stream)
            for key in indicators:
                _check(row[key] in (None, 0), f"unsupported {key}")
            phase = call.phase.label.split(":")[0]
            if kind != "KERNEL":
                if mode != "reference" and phase in _ADJACENT:
                    # CUPTI copyKind: 8 = DtoD (FP32 scores), 2 = DtoH (one int64 stop check).
                    vocab = 51866 if scope == "transcription" else 131
                    expected = (8, 4 * vocab) if phase == "filter" else (2, 8)
                    _check(kind == "MEMCPY" and (row["copyKind"], row["bytes"]) == expected,
                           f"unexpected memory operation in {phase}")
                continue
            short, symbol = strings.get(row["shortName"]), strings.get(row["demangledName"])
            _check(short and symbol, "unresolved kernel name")
            if mode != "reference" and phase == "decoder_step":
                _check(call.kind == "COOPERATIVE" and row["launchType"] == 2, "not a direct cooperative launch")
                _check(short in ("wmk_decoder_range", "wmk::wmk_decoder_range") and decoder in (None, symbol),
                       f"unexpected decoder symbol: {symbol}")
                if decoder is None:
                    decoder, scope = symbol, _scope(symbol)
            else:
                _check(call.kind == "KERNEL" and row["launchType"] == 1
                       and "wmk::" not in symbol and "wmk_decoder_range" not in symbol
                       and "wmk_decoder_range" not in short,
                       f"unexpected decoder or launch type in {phase}")
                if mode != "reference" and phase in _ADJACENT:
                    base = _ADJACENT[phase]
                    _check(short.split("::")[-1] == base and re.match(rf"(?:void )?at::native::{base}<", symbol),
                           f"unexpected {phase} kernel: {short}")
    _check(len(streams) == 1 or mode == "reference", "unexpected device/context/stream")
    _check(decoder or mode == "reference", "missing decoder specialization")
    return sorted(streams), decoder, scope


def _prefill_noops(phase, log):
    """No exception for a launch, copy, or any submission in a cached step.

    Nsight omits GPU activities for size-zero cuBLAS workspace memsets. Match
    their exact positions to two CUPTI byte audits of the same shared prefill.
    """
    missing = [c for c in phase.calls if not c.gpu]
    if not missing:
        return set()
    _check(phase.label=='prefill' and all(c.name=='cudaMemsetAsync' for c in missing),
           'missing GPU activity in prefill')
    audit = log.get('prefill_audit',{})
    _check(isinstance(audit,dict) and audit.get('method')=='cupti-enter-v1' and audit.get('repeats')==2
           and re.fullmatch(r'[a-f0-9]{64}',str(audit.get('audit_sha256','')))
           and all(audit.get(k)==log[k] for k in ('clip_sha256','binary_sha256','revision','device')),
           'missing GPU activity without matching prefill byte audit')
    names = {'cudaLaunchKernel':'K', 'cudaLaunchKernelExC':'X', 'cudaMemcpyAsync':'C'}
    pattern = ''.join(('S' if c.gpu else '0') if c.name=='cudaMemsetAsync' else names.get(c.name,'')
                      for c in phase.calls)
    _check(pattern==audit.get('pattern') and pattern.count('0')==len(missing),
           'prefill activity differs from CUPTI byte audit')
    return {id(c) for c in missing}


def _counts(phases, mode, log):
    counts, auxiliary = [], Counter()
    noops = _prefill_noops(phases[0],log)
    if noops: auxiliary['audited_prefill_zero_byte_memset_calls']=len(noops)
    last = None
    previous_start = None
    for phase in phases:
        group = phase.label.split(":")[0]
        kernels = 0
        for call in phase.calls:
            if id(call) in noops: continue
            _check(call.gpu, f"missing GPU activity for {call.name} in {phase.label}")
            if mode != "reference":
                if group == 'prefill':
                    # Upstream cuBLAS launches can overlap *inside* the preparation phase.
                    # The first filter must still begin after all those activities finish.
                    _check(previous_start is None or previous_start <= call.gpu[0], 'reordered prefill')
                    previous_start = call.gpu[0]
                    if last is not None and last > previous_start:
                        auxiliary['prefill_overlapping_intervals'] += 1
                    last = max(last or 0, call.gpu[1])
                else:
                    _check(last is None or last <= call.gpu[0], "out-of-order GPU work on one stream")
                    last = call.gpu[1]
            if call.kind in ("COOPERATIVE", "KERNEL"):
                kernels += 1
            if group != "decoder_step" or call.kind in ("MEMCPY", "MEMSET"):
                auxiliary[f"{group}_{call.kind.lower()}"] += 1
        _check(kernels > 0, f"no kernels in {phase.label}")
        if mode != "reference" and group in _ADJACENT:
            expected = ["KERNEL", "MEMCPY"] if group == "select" else ["MEMCPY", "KERNEL"]
            if phase.label == "filter:0":  # initial blank/EOT suppression as well as the shared mask
                expected.append("KERNEL")
            _check([c.kind for c in phase.calls] == expected, f"unexpected work in {phase.label}")
        if group == "decoder_step":
            if mode != "reference":
                _check(len(phase.calls) == len(phase.layers) == kernels, f"wrong launch count in {phase.label}")
                for layer, call in zip(phase.layers, phase.calls, strict=True):
                    _check(layer.contains(call), f"launch not in {layer.label} of {phase.label}")
            counts.append(kernels)
    return counts, dict(auxiliary)


def _sha256(path):
    with path.open("rb") as f:
        _check(path.stat().st_size, f"empty {path.name}")
        return hashlib.file_digest(f, "sha256").hexdigest()


def _unique_keys(pairs):
    obj = dict(pairs)
    _check(len(obj) == len(pairs), "duplicate JSON log field")
    return obj


def verify(sqlite: Path, mode: str, log: Path, raw: Path) -> dict:
    """Return a summary, or raise on incomplete, unexpected or ambiguous evidence."""
    log_bytes = log.read_bytes()
    data = json.loads(log_bytes, object_pairs_hook=_unique_keys)
    steps = _steps(data, mode)
    _check(not raw.samefile(sqlite) and not raw.samefile(log), "raw report must be a separate file")
    with closing(sqlite3.connect(sqlite.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA trusted_schema=OFF")
        version, tables = _schema(db)
        strings = {}
        for key, value in db.execute("SELECT id,value FROM StringIds"):
            _check(type(key) is int and key not in strings and isinstance(value, str), "bad string table")
            strings[key] = value
        tid, phases = _ranges(db, strings, steps, mode)
        by_id, outside = _submissions(db, tables, strings, tid, phases, mode)
        streams, symbol, scope = _activities(db, tables, strings, tid & ~_TID_MASK, by_id, outside, mode)
        counts, auxiliary = _counts(phases, mode, data)
        if "TARGET_INFO_GPU" in tables:
            devices = {(i, name) for i, name in db.execute("SELECT id,name FROM TARGET_INFO_GPU")}
            _check(all((i, data["device"]) in devices for i, _, _ in streams), "device mismatch")
        if "synthetic" in data:
            _check(data["synthetic"] is (scope == "fixture"), "synthetic flag contradicts decoder shape")
    return {
        **{key: data[key] for key in _IDENTITY}, "mode": mode, "status": "PASS", "scope": scope,
        "schema_version": version, "raw_sha256": _sha256(raw), "sqlite_sha256": _sha256(sqlite),
        "log_sha256": hashlib.sha256(log_bytes).hexdigest(), "global_tid": tid, "device_context_streams": streams,
        "selections": steps + 1, "steps": steps, "stop_reason": data["stop_reason"],
        "kernels": sum(counts), "launches_per_step": counts if mode == "reference" else counts[0],
        "layer_schedule": _SCHEDULE[mode], "decoder_symbol": symbol, "auxiliary_counts": auxiliary,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        "Example: python -m wmk.trace --sqlite full.sqlite --raw full.nsys-rep "
        "--log tokens.json --mode full --out summary.json"))
    for name in ("sqlite", "raw", "log", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--mode", choices=_SCHEDULE, required=True)
    args = parser.parse_args(argv)
    for source in (args.sqlite, args.raw, args.log):
        if args.out.resolve() == source.resolve() or (source.exists() and args.out.exists() and args.out.samefile(source)):
            parser.error("output must not replace an input")
    try:
        summary = verify(args.sqlite, args.mode, args.log, args.raw)
    except (ValueError, sqlite3.Error, OSError) as exc:
        summary = {"status": "FAIL", "mode": args.mode, "error": str(exc)}
        with suppress(OSError, ValueError):
            summary["raw_sha256"] = _sha256(args.raw)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    if summary["status"] != "PASS":
        parser.error(summary["error"])


if __name__ == "__main__":
    main()
