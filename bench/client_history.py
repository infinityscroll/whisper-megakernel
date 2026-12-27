"""Offline derivation only. Never rerun inference or overwrite the historical archive."""
import argparse
import json
from pathlib import Path
from statistics import median

from wmk.contract import ROOT, SPEC, read_json, sha
from wmk.holdout import HOLDOUT
from wmk.options import FASTER
from .bridge_report import bridge_rows, shared_input
from .pro_report import EXTRA, load, require
from .report import WRAPPER, bound, decision_log_ok, number

ARCHIVE = ROOT / 'results/optimized'
CHECKED = ROOT / 'results/client-history.json'
COLUMNS = ['audio', 'encoder', 'prefill', 'decoder_step', 'filter', 'select', 'top_level_sum']
CLOCKS = ['host_ms', 'stream_ms']


def phase_totals(events, decisions, *, captured_prefill=False):
    """Phases.report() logs completed spans (inner before outer), not disjoint work."""
    names = ['audio', 'encoder'] + ([] if captured_prefill else ['cache_setup']) + ['prefill']
    for d in range(decisions):
        names.extend([f'filter:{d}', 'stop_wait', f'select:{d}'])
        if d + 1 < decisions:
            names.append(f'decoder_step:{d}')
    require([e['phase'] for e in events] == names, 'missing, reordered or extra phase')
    result = {}
    for clock in CLOCKS:
        totals = dict.fromkeys(COLUMNS[:-1], 0.)
        for event in events:
            value = event[clock]
            require(number(value) and value >= 0, 'invalid interval')
            phase = event['phase'].partition(':')[0]
            if phase in totals:  # cache_setup inside prefill; stop_wait inside select
                totals[phase] += value
        result[clock] = [*totals.values(), sum(totals.values())]
    return result


def audit(rows, tokens):
    if rows[0]['mode'] in (*WRAPPER, 'full-cli'):
        for r in rows:
            require(decision_log_ok(r) and r['prompt'] == tokens['prompt'] and
                    r['scalar_stop_checks'] == r['decisions'] == len(r['selected_ids']) == r['steps'] + 1
                    and r['tokens'] == r['decisions'] - (r['stop_reason'] == 'eot'), 'invalid decisions')
        return dict(n=len(rows), max_decisions=max(r['decisions'] for r in rows),
                    eot=sum(r['stop_reason'] == 'eot' for r in rows),
                    length=sum(r['stop_reason'] == 'length' for r in rows))
    for r in rows:
        require(r['selected_ids'] is None and r['stop_reason'] == 'unobservable' and
                len(r['output_ids']) == r['tokens'] <= SPEC['max_decisions'], 'invalid package output')
        if r['mode'].startswith('faster-'):
            opts = r['effective']
            require(opts['max_new_tokens'] is None and sorted(opts['suppress_tokens']) == tokens['always'],
                    'stock cap or suppression changed')
    return dict(n=len(rows), max_returned_ids=max(r['tokens'] for r in rows), stop='unobservable')


def derive():
    audio = ROOT / 'manifests/audio.json'
    token_path = ROOT / 'manifests/tokens.json'
    tokens = read_json(token_path)
    debug = {r['id']: r for r in read_json(audio)['clips'] if r['split'] == 'debug'}
    held = {r['id']: r for r in read_json(HOLDOUT)['clips']}
    env = read_json(ARCHIVE / 'environment.json')
    files = [audio, HOLDOUT, token_path, ROOT / 'manifests/experiment.json', ARCHIVE / 'environment.json']
    require(env['role'] == 'development' and SPEC['max_decisions'] == 224, 'wrong experiment')
    reports = {}
    for plan, cases, modes, repeats in [
            ('pro-holdout', held, SPEC['modes'], 2), ('pro-debug', debug, SPEC['modes'] + EXTRA, 2),
            ('pro-audio', held, ['full', 'faster-shared-audio'], 1)]:
        if repeats == 2:
            load(ARCHIVE, plan, cases, modes, env)  # original identity, counts, order and decision gates
        else:
            shared_input(ARCHIVE / 'pro-audio-0', cases, env)
        for repeat in range(repeats):
            folder = ARCHIVE / f'{plan}-{repeat}'
            evidence, timings, phases = [folder / name for name in ('evidence.json', 'timings.jsonl', 'phases.jsonl')]
            files.extend([evidence, timings, phases])
            info = read_json(evidence)
            require(info['options']['faster'] == FASTER and info['options']['decode']['sample_len'] is None,
                    'changed default limits')
            timed = [json.loads(line) for line in timings.read_text().splitlines()]
            caps = {m: audit([r for r in timed if r['mode'] == m], tokens) for m in modes}
            totals = {}
            for line in phases.read_text().splitlines():
                row = json.loads(line)
                if row['mode'] != 'full':
                    continue
                cid = row['clip_id']
                require(bound(row, env) and row['rep'] == -1 and row['repeat'] == repeat and cid not in totals
                        and row['clip_sha256'] == cases[cid]['sha256'] and not row.get('error'), 'bad warmup')
                counts = {r['decisions'] for r in timed if r['mode'] == 'full' and r['clip_id'] == cid}
                require(len(counts) == 1, 'unstable decision count')
                totals[cid] = phase_totals(row['phases'], counts.pop())
            require(totals.keys() == cases.keys(), 'missing full warmup')
            medians = {clock: [round(median(v), 6) for v in zip(*(t[clock] for t in totals.values()))]
                       for clock in CLOCKS}
            by_clip = {cid: [[round(x, 6) for x in t[c]] for c in CLOCKS] for cid, t in totals.items()}
            reports[folder.name] = dict(timed_cap_audit=caps, full_warmup_median=medians, full_by_clip=by_clip)
    for name, cases, n in [('bridge', held, 5), ('bridge-debug', debug, 10)]:
        path = ARCHIVE / f'{name}.json'
        files.append(path)
        raw = read_json(path)
        require(bound(raw, env) and raw['ct2_generate']['max_length'] == 448 and
                raw['ct2_generate']['suppress_tokens'] == tokens['always'], 'direct CT2 cap or suppression changed')
        bridge_rows(raw, cases, n)
    return dict(scope='Historical PRO development only. Timed stops are not inferred for warmups or packages.',
                **{k: env[k] for k in ('device', 'revision', 'binary_sha256')},
                inputs_sha256={str(p.relative_to(ROOT)): sha(p) for p in files},
                by_clip_clocks=CLOCKS, columns=COLUMNS,
                limits=dict(decisions=224, stock_max_new_tokens=None, direct_max_length=448), runs=reports)


def render():
    # One line per clip keeps the checked-in derivation compact and diffable.
    return json.dumps(derive(), allow_nan=False, separators=(',', ':')).replace(']],"', ']],\n"') + '\n'


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, help='write to a new path instead of testing the checked-in derivation')
    args = parser.parse_args()
    text = render()
    if args.out:
        with args.out.open('x') as f:
            f.write(text)
    else:
        require(text == CHECKED.read_text(), 'client history drift')
        print('Historical PRO replay matched', sha(CHECKED))
