"""Validate the complete request stream, then score each resident pair separately on CPU."""
from collections import defaultdict
import json
from statistics import median

import numpy as np

from wmk.contract import ROOT, read_json
from wmk.options import FASTER
from .client_history import COLUMNS, CLOCKS, phase_totals
from .client_plan import (DIRECT, ENCODERS, PLAN, STOCK, blocks, cases, check_output, cold_request,
                          direct_options, guard_split, require, application)
from .report import bound, corpus, number, paired_reduction, resample, table

BUDGET_MIB = read_json(ROOT / 'manifests/gpu.json')['device_budget_gib'] * 1024


def check_startup(row, proof):
    meta = row['worker']
    mode = row['mode']
    require(meta['mode'] == mode and 0 < meta['init_ms'] < row['spawn_to_first_ms']
            and 0 < meta['init_excluding_checksums_ms'] <= meta['init_ms'], 'invalid startup')
    if mode in ENCODERS:
        live = meta['build']
        front, decoder = application(mode, proof.get('application', 'plain'))
        require(meta.get('frontend','eager')==front and meta.get('decoder','full')==decoder,
                'application schedule mismatch')
        if front == 'graph':
            graphs = meta['graphs']
            require(meta['graph_capture_ms']>0 and set(graphs['stages'])=={'encoder','prefill'}
                    and all(x['nodes']['kernel']>0 for x in graphs['stages'].values())
                    and graphs.get('decoder_graphs',0)==(223 if decoder=='graph32' else 0)
                    and graphs.get('decoder_nodes_per_graph',0)==(32 if decoder=='graph32' else 0),
                    'missing or incorrect captured application nodes')
        require(bound(live, proof['live']) and live['plan'] == proof['live']['plan'] and
                meta['modules']['faster_whisper'] == (mode == 'wmk-ct2') and
                live['preset'] == proof['live']['preset'] and row['string_pcm'] == row['string_file'] == row['output']['text'],
                'changed binary or public string API disagreement')
    else:
        require(not meta['modules']['torch'] and not meta['modules']['whisper'] and
                meta['compute_type'] == 'float16' and meta['max_length'] == 448 and
                meta['options'] == (FASTER if mode == STOCK else direct_options(448)), 'changed CT2 worker')


class Audit:
    """Reject the first invalid request; never silently drop outliers, clips or failed arms."""
    def __init__(self, split, proof, pcm):
        guard_split(split, proof['live'])
        self.split, self.proof, self.pcm = split, proof, pcm
        self.cohort = proof['accented'] if split == 'accented' else cases(split)
        self.clips = {**cases('debug'), **self.cohort}
        self.previous_end = 0
        self.outputs, self.references = {}, {}
        self.profiles = defaultdict(list)
        self.samples = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        self.starts = []

    def add(self, expected, row):
        require(all(row[k] == v for k, v in expected.items()) and not row.get('error'), 'wrong request or order')
        cid, name, out = row['clip_id'], row['mode'], row['output']
        clip = self.clips[cid]
        require(row['clip_sha256'] == clip['sha256'] and row['reference'] == clip['text'] and
                row['normalized_reference'].strip() and self.references.setdefault(cid, row['normalized_reference'])
                == row['normalized_reference'], 'changed reference or input')
        require(self.previous_end <= row['start_ns'] < row['end_ns'] and number(row['latency_ms'])
                and row['latency_ms'] == (row['end_ns'] - row['start_ns']) / 1e6, 'invalid or overlapping interval')
        self.previous_end = row['end_ns']
        check_output(name, out, selected_app=self.proof.get('application','plain'))
        if row['scope'] != 'file':
            require(row['pcm_sha256'] == self.pcm[cid], 'unmatched PCM')
        if row['scope'] == 'endpoint':
            e = row['endpoint']
            require(row['start_ns'] <= e['endpoint_ns'] <= e['final_ns'] <= e['receipt_ns'] == row['end_ns'],
                    'invalid endpoint timestamp')
            if self.split == 'accented':
                tail_ns = (clip['samples'] - clip['last_end_sample']) * 62500
                require(0 < e['speech_end_ns'] <= row['start_ns'] - tail_ns, 'early endpoint or lost tail')
            else:
                require(e['speech_end_ns'] is None, 'unavailable speech end')
        if name == 'wmk-openai' and cid in self.proof['oracle']:
            require([out['text'], out['selected_ids'], out['stop_reason']] == self.proof['oracle'][cid],
                    'public client disagreed with release oracle')
        if name != 'wmk-openai' and cid in self.proof['oracle']:
            control = 'hybrid' if name == 'wmk-ct2' else 'stock'
            require(out['output_ids'] == self.proof['bridge'][cid][control], 'CT2 vs bridge debug drift')
        signature = (out['output_ids'], out['text'], row['normalized_text'], out['stop_reason'])
        require(self.outputs.setdefault((name, cid), signature) == signature,
                f'{name} changed IDs/text/stop across boundaries or passes: {cid}')
        if (STOCK, cid) in self.outputs and (DIRECT, cid) in self.outputs:
            stock, direct = self.outputs[STOCK, cid], self.outputs[DIRECT, cid]
            require(stock[0] == direct[0] and stock[1].strip() == direct[1].strip(), 'direct CT2 vs stock drift')
        for sample in (row['before'], row['after']):
            require(0 <= sample['used_mib'] <= BUDGET_MIB, 'VRAM budget')
            if row['stage'] != 'cold':
                require(sample['compute_processes'] == 2 and min(sample['sm_mhz'], sample['mem_mhz']) > 0,
                        'unexpected tenancy or missing clocks')
        require(('phases' in row) == (row['stage'] == 'profile'), 'instrumented timing or missing profile')
        if row['stage'] == 'cold':
            check_startup(row, self.proof)
            self.starts.append(dict(mode=name, pair=row['pair'], repeat=row['repeat'], init_ms=row['worker']['init_ms'],
                                    verify_ms=sum(s['ms'] for s in row['worker']['digest_scans']),
                                    first_file_ms=row['latency_ms'], spawn_to_first_ms=row['spawn_to_first_ms'],
                                    device_delta_mib=row['after']['used_mib'] - row['before']['used_mib']))
        elif row['stage'] == 'profile':
            totals = phase_totals(row['phases'], out['decisions'],
                                  captured_prefill=out.get('frontend') == 'graph')
            self.profiles[name, row['repeat']].append(dict(**totals, file_read=out['timings_ms']['file_read']))
        elif row['stage'] == 'timed':
            self.samples[(row['scope'], *row['pair'])][name][cid].append(row)

    def summary(self):
        profiles = []
        for (name, repeat), rows in self.profiles.items():
            totals = {clock: dict(zip(COLUMNS, map(median, zip(*(r[clock] for r in rows))))) for clock in CLOCKS}
            profiles.append(dict(mode=name, repeat=repeat, median_file_read_ms=median(r['file_read'] for r in rows),
                                 **totals))
        comparisons = [contrast(key, group, self.clips, self.split) for key, group in self.samples.items()]
        summary = dict(split=self.split, cold=self.starts, profile_medians=profiles, comparisons=comparisons)
        if 'application' in self.proof:
            summary['application']=self.proof['application']
        return summary


def describe(data, clips):
    ids = sorted(data)
    latency = [median(r['latency_ms'] for r in data[cid]) for cid in ids]
    all_rows = [r for cid in ids for r in data[cid]]
    observations = [r[when] for r in all_rows for when in ('before', 'after')]
    edits, words = np.asarray([corpus([data[cid][0]]) for cid in ids]).T
    stats = dict(speakers=len(ids), timed_requests=len(all_rows), median_ms=median(latency),
                 p95_clip_ms=float(np.quantile(latency, .95)) if len(ids) >= 20 else None,
                 p99_request_ms=float(np.quantile([r['latency_ms'] for r in all_rows], .99)) if len(all_rows) >= 100 else None,
                 median_rtf=median(ms / (1000 * clips[cid]['duration_s']) for cid, ms in zip(ids, latency)),
                 errors=int(edits.sum()), words=int(words.sum()), wer=float(edits.sum() / words.sum()),
                 observed_truncated_clips=sum(data[cid][0]['output']['truncated'] is True for cid in ids)
                 if all_rows[0]['mode'] in ENCODERS else None,
                 max_sampled_device_mib=max(s['used_mib'] for s in observations),
                 **{key: median(s[key] for s in observations) for key in ('sm_mhz', 'mem_mhz', 'temp_c', 'power_w')})
    if all_rows[0]['scope'] == 'endpoint':
        for start, end, label in [('endpoint_ns', 'receipt_ns', 'endpoint_to_receipt_ms'),
                                  ('speech_end_ns', 'endpoint_ns', 'endpoint_wait_ms'),
                                  ('speech_end_ns', 'receipt_ns', 'speech_end_to_receipt_ms')]:
            stats[label] = None
            if all_rows[0]['endpoint'][start] is not None:
                stats[label] = median(median((r['endpoint'][end] - r['endpoint'][start]) / 1e6
                                             for r in data[cid]) for cid in ids)
    return stats, latency, edits, words


def contrast(key, group, clips, split):
    scope, left, right = key
    a, b = group[left], group[right]
    require(a.keys() == b.keys(), 'unpaired speakers')
    x, u, e, words = describe(a, clips)
    y, v, f, words2 = describe(b, clips)
    require(np.array_equal(words, words2) and np.all(words > 0), 'invalid corpus denominator')
    delta = 100 * (e - f).sum() / words.sum()
    reduction, ci = paired_reduction(u, v)
    draws = resample(len(e))
    quality_ci = np.quantile(100 * (e - f)[draws].sum(axis=1) / words[draws].sum(axis=1), [.025, .975])
    matched = (abs(x['sm_mhz'] / y['sm_mhz'] - 1) <= PLAN['maximum_median_sm_clock_difference'] and
               abs(x['mem_mhz'] / y['mem_mhz'] - 1) <= PLAN['maximum_median_memory_clock_difference'] and
               abs(x['temp_c'] - y['temp_c']) <= PLAN['maximum_median_temperature_difference_c'])
    primary = list(key) == PLAN['primary'] and split == 'test'
    gate = None
    if primary:
        gate = bool(matched and not x['observed_truncated_clips'] and ci[0] >= PLAN['minimum_reduction'] and
                    quality_ci[1] <= PLAN['maximum_wer_increase_pp'])
    paired = [dict(clip_id=c, speaker=clips[c]['speaker'], candidate_ms=u[i], control_ms=v[i],
                   candidate_edits=int(e[i]), control_edits=int(f[i]), words=int(words[i]))
              for i, c in enumerate(sorted(a))]
    disagreements = {field: sum(a[c][0]['output'][field] != b[c][0]['output'][field] for c in a)
                     for field in ('text', 'output_ids')}
    disagreements['normalized_text'] = sum(a[c][0]['normalized_text'] != b[c][0]['normalized_text'] for c in a)
    return dict(scope=scope, candidate=left, control=right, metrics={left: x, right: y}, paired=paired,
                reduction=float(reduction), speedup=y['median_ms'] / x['median_ms'],
                reduction_ci95=ci.tolist() if split != 'debug' else None, wer_delta_pp=float(delta),
                wer_delta_pp_ci95=quality_ci.tolist() if split != 'debug' else None,
                wer_qualified=bool(delta <= PLAN['maximum_wer_increase_pp']) if split != 'debug' else None,
                disagreements=disagreements,
                thermal_and_clocks_matched=matched, primary=primary, conservative_primary_gate=gate)


def review(path, split, proof, pcm):
    audit = Audit(split, proof, pcm)
    with path.open() as data:
        for launch, block in blocks(split, audit.cohort):
            for expected in [*(cold_request(n, block) for n in launch), *block]:
                line = data.readline()
                require(line, 'incomplete schedule')
                audit.add(expected, json.loads(line))
        require(data.read() == '', 'extra requests')
    return audit.summary()


def markdown(summary):
    rows = []
    for c in summary['comparisons']:
        a, b = c['candidate'], c['control']
        x, y = c['metrics'][a], c['metrics'][b]
        interval = c['reduction_ci95']
        ci = f' [{interval[0]:+.2%}, {interval[1]:+.2%}]' if interval else ''
        rows.append([c['scope'], a, b, f"{x['median_ms']:.2f}", f"{y['median_ms']:.2f}",
                     f"{c['reduction']:+.2%}{ci}", f"{c['speedup']:.3f}×", f"{x['errors']}/{x['words']}",
                     f"{y['errors']}/{y['words']}", 'yes' if c['thermal_and_clocks_matched'] else 'NO'])
    return table(['Boundary', 'A', 'B', 'A ms', 'B ms', 'Reduction [95% CI]', 'Speedup',
                  'A edits/words', 'B edits/words', 'Conditions matched'], rows)
