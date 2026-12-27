"""Require all four isolated direct-kernel Nsight Compute captures, never their runtimes."""
import argparse
import csv
import json
import math
from pathlib import Path

from wmk.contract import SPEC, read_json, sha
from .schedule_controls import IDENTITY, require_same


METRICS = (
    'dram__bytes_op_read.sum', 'dram__bytes_op_write.sum',
    'dram__throughput.avg.pct_of_peak_sustained_elapsed', 'sm__throughput.avg.pct_of_peak_sustained_elapsed',
    'sm__warps_active.avg.pct_of_peak_sustained_active', 'smsp__warps_eligible.avg.per_cycle_active',
    *(f'smsp__warp_issue_stalled_{r}_per_warp_active.pct'
      for r in ('barrier', 'membar', 'long_scoreboard', 'short_scoreboard')),
    *(f'l1tex__t_sectors_pipe_lsu_mem_local_op_{op}.sum' for op in ('ld', 'st')),
)


def metrics(path):
    with path.open(newline='') as f:
        rows = csv.reader(f)
        header = next((r for r in rows if 'Kernel Name' in r), [])
        if any(header.count(k) != 1 for k in ('Kernel Name', *METRICS)):
            raise ValueError(f'missing or ambiguous metrics in {path}')
        name = header.index('Kernel Name')
        row, = [r for r in rows if len(r) > name and r[name].strip()]
    if 'wmk_decoder_range' not in row[name]:
        raise ValueError('not the decoder')
    data = {k: float(row[header.index(k)].replace(',', '')) for k in METRICS}
    if not all(math.isfinite(x) and x >= 0 for x in data.values()):
        raise ValueError('unavailable profiler metrics')
    return data


def collect(directory):
    captures = []
    for p in SPEC['positions']:
        stem = directory/f'p{p}'
        csv_path, raw, log = [stem.with_suffix(s) for s in ('.csv', '.ncu-rep', '.json')]
        data = read_json(log)
        if not captures:
            first = data
        require_same(data, first, (*IDENTITY, 'preset', 'harness_sha256', 'gates', 'portable_gates',
                                   'driver', 'clips', 'replay_indexes'))
        check, = data['fixed_checks']
        if (data['task'] != 'probe' or data['status'] != 'PASS' or data['probe'] != p or check['p'] != p
                or not raw.stat().st_size or check['oracle']['failed'] or (p >= 227 and not check['forced'])):
            raise ValueError(f'incomplete or mislabelled p={p} capture')
        captures.append(dict(p=p, clip_id=check['clip_id'], forced=check['forced'], metrics=metrics(csv_path),
                             ncu_sha256=sha(raw), csv_sha256=sha(csv_path), log_sha256=sha(log)))
    return dict(**{k: first[k] for k in (*IDENTITY, 'preset')}, captures=captures, mode='full',
                clock_control='none', qualified=False, scope='debug direct-step counters; not timing')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', nargs='?', type=Path, help='without a directory print the ncu metric list')
    root = parser.parse_args().directory
    print(json.dumps(collect(root), indent=2, allow_nan=False) if root else ','.join(METRICS))
