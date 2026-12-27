"""CPU-only protocol checks. Synthetic rows here are never application evidence."""
from collections import Counter, defaultdict
from copy import deepcopy
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from bench import client_study, client_worker
from bench.client_history import ARCHIVE, CHECKED, phase_totals, render
from bench.client_plan import (CAP, DIRECT, ENCODERS, PLAN, STOCK, TOKENS, blocks, cases, check_manifest,
                               check_output, check_release, cold_request, direct_options)
from bench.client_report import contrast, markdown, review
from wmk import transcriber
from wmk.contract import ROOT, SPEC, Decisions, read_json
from wmk.options import FASTER


def events():
    names = ['audio', 'encoder', 'cache_setup', 'prefill', 'filter:0', 'stop_wait', 'select:0',
             'decoder_step:0', 'filter:1', 'stop_wait', 'select:1']
    return [dict(phase=k, stream_ms=1., host_ms=2.) for k in names]


def test_history_recomputed_offline():
    if not CHECKED.is_file() and not (ARCHIVE / 'environment.json').is_file():
        pytest.skip('source-only staging bundle')
    assert render() == CHECKED.read_text()
    runs = read_json(CHECKED)['runs']
    for i, expected in enumerate((69.142096, 69.245296)):
        result = runs[f'pro-holdout-{i}']
        assert len(result['full_by_clip']) == 32
        assert result['full_warmup_median']['stream_ms'][3] == expected
        assert result['timed_cap_audit']['full'] == dict(n=160, max_decisions=77, eot=160, length=0)
        assert result['timed_cap_audit'][STOCK]['stop'] == 'unobservable'


def test_nested_events_never_add_child_or_other_clock():
    e = events()
    assert phase_totals(e, 2) == dict(stream_ms=[1, 1, 1, 1, 2, 2, 8], host_ms=[2, 2, 2, 2, 4, 4, 16])
    for broken in (e[:-1], e + [e[7]], e[::-1], [dict(e[0], host_ms=np.nan), *e[1:]]):
        with pytest.raises(ValueError):
            phase_totals(broken, 2)


def test_complete_seeded_predecessors_including_warmup():
    check_manifest()
    schedule = list(blocks('test', cases('test')))
    assert len(schedule) == 10 and schedule == list(blocks('test', reversed(list(cases('test')))))
    counts, positions = defaultdict(Counter), defaultdict(Counter)
    for launch, block in schedule:
        previous = launch[-1]
        for r in block:
            assert r['predecessor'] == previous
            previous = r['mode']
            if r['stage'] == 'timed':
                key = (tuple(r['pair']), r['scope'], r['clip_id'])
                counts[key][r['mode'], r['predecessor']] += 1
                positions[key][r['mode'], r['order']] += 1
    for histograms in (counts, positions):
        assert len(histograms) == 32 * 9
        assert all(sorted(counts.values()) == [5] * 4 for counts in histograms.values())


def candidate(mode='wmk-openai', ids=None):
    ids = ids or [492, TOKENS['eot']]
    log = Decisions(TOKENS['eot'])
    for t in ids:
        log.select(t)
    return dict(**log.log(), output_ids=ids[:-1] if log.stop_reason == 'eot' else ids,
                backend=ENCODERS[mode], text='We', truncated=log.stop_reason == 'length', cap=CAP,
                mode='full', prompt=TOKENS['prompt'], timings_ms=dict(file_read=.1))


def test_caps_and_stops_are_not_inferred_from_token_counts():
    for mode in ENCODERS:
        for ids in ([492] * CAP, [492] * (CAP - 1) + [TOKENS['eot']], [492, TOKENS['eot']]):
            out = candidate(mode, ids)
            check_output(mode, out)
            for changed in (dict(decisions=1), dict(cap=114), dict(backend='other'),
                            dict(truncated=not out['truncated']), dict(steps=0)):
                with pytest.raises(ValueError):
                    check_output(mode, dict(out, **changed))
    with pytest.raises(ValueError):
        check_output(STOCK, candidate())
    assert direct_options(448)['max_length'] == 448
    with pytest.raises(ValueError):
        direct_options(228)


def test_release_guard_must_not_accept_a_pro_or_unqualified_build():
    base = dict(device=PLAN['device'], binary_sha256='0'*64, revision='a'*40)
    plan = dict(grid=2, sm_count=2, cooperative=True, clock_probe=False, binary_version=120,
                active_per_sm=1, grid_factor=1)
    policy = dict(tf32=False, cudnn_tf32=False, reduced_precision_reduction=False, fp16_accumulation=False)
    env = dict(**base, visible_gpus=1, role='release', pinned_release_stack=True, compute_capability=[12, 0],
               hardware=plan, math=policy, sources={}, options={'faster-whisper': FASTER})
    live = dict(**base, plan=plan, preset='portable', role='release', math=policy, sources={})
    replay = [dict(mode=m, kind=k, p=p, failed=[]) for m in ('full', 'layerwise') for k, pp in
              [('identical', SPEC['positions']), ('chain', range(4, 36))] for p in pp]
    entry = dict(audio=[dict(candidate(), mode='reference', attention='stock')], replay=replay)
    checks = dict(**base, status='PASS', release_recheck=True, bitwise_partition_match=True, failures=[],
                  gates=read_json(ROOT/'tests/tolerances.json')['real'], clips=dict.fromkeys(cases('debug'), entry))
    traces = {m: dict(**base, mode=m, scope='transcription', status='PASS', steps=1, selections=2,
                      kernels=n, launches_per_step=n) for m, n in [('full', 1), ('layerwise', 32), ('reference', 8)]}
    traces['positive'] = dict(**base, status='PASS', scope='fixture')
    traces['negative'] = dict(status='FAIL', error='wrong layer range count for mode')
    assert check_release(env, live, checks, traces)
    for target, field, bad in [(env, 'device', 'NVIDIA RTX PRO 6000 Blackwell'), (env, 'visible_gpus', 2),
            (env, 'pinned_release_stack', False), (live, 'binary_sha256', 'f'*64), (live, 'preset', 'ordered'),
            (plan, 'grid', 6), (plan, 'clock_probe', True), (policy, 'tf32', True), (checks, 'gates', {}),
            (checks, 'failures', [True]), (entry, 'replay', replay[:-1]), (traces['negative'], 'status', 'PASS'),
            (traces['full'], 'kernels', 2), (traces['reference'], 'scope', 'fixture')]:
        original, target[field] = target[field], bad
        with pytest.raises(ValueError):
            check_release(env, live, checks, traces)
        target[field] = original
    for item in (env, live, checks, traces['positive'], traces['reference'], traces['full'], traces['layerwise']):
        item['device'] = PLAN['development_device']
    env.update(role='development', pinned_release_stack=False)
    live.update(role='development', preset='ordered')
    plan.update(grid=6, grid_factor=3, active_per_sm=3)
    assert check_release(env, live, checks, traces, target='development')
    with pytest.raises(ValueError):
        check_release(env, live, checks, traces)
    with pytest.raises(ValueError, match='not authorized'):
        client_study.guard_split('test', live)


def test_stock_consumes_every_segment_and_rejects_shorter_ct2_limit():
    opts = SimpleNamespace(**dict(FASTER, temperatures=[0.], suppress_tokens=TOKENS['always']))
    info = SimpleNamespace(language='en', transcription_options=opts)
    done = []

    def segments():
        yield SimpleNamespace(text=' One', tokens=[3])
        yield SimpleNamespace(text=' two', tokens=[4])
        done.append(True)

    def transcribe(path, **options):
        assert path == 'clip' and options['max_new_tokens'] is None
        options['suppress_tokens'].clear()  # must not mutate the next request
        return segments(), info

    text, ids, actual = client_worker.stock(SimpleNamespace(transcribe=transcribe), 'clip')
    assert done and text == ' One two' and ids == [3, 4] and FASTER['suppress_tokens'] == [-1]
    client_worker.check_stock(actual)
    opts.max_new_tokens = 224
    with pytest.raises(ValueError):
        client_worker.check_stock(actual)


@pytest.mark.parametrize('mode', ENCODERS)
def test_worker_uses_real_host_clients_and_fresh_buffers(monkeypatch, mode):
    pcm = np.linspace(-1, 1, 1733, dtype=np.float32)
    seen = []

    def fake_device(audio, *, profile=False):
        np.testing.assert_array_equal(audio, pcm)
        assert all(not np.shares_memory(audio, prev) for prev in seen)
        seen.append(audio)
        return dict(candidate(mode), scalar_stop_checks=2, phases=events() if profile else [])

    monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(cuda=SimpleNamespace(
        reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 0)))
    monkeypatch.setattr(transcriber, '_open', lambda _: fake_device)
    for module in (transcriber, client_worker):
        monkeypatch.setattr(module, 'load_pcm', lambda _: pcm.copy())
    engine = transcriber.Transcriber(encoder=ENCODERS[mode])
    sync = []
    for scope, stage in [('file', 'cold'), ('pcm', 'timed'), ('endpoint', 'timed'), ('file', 'profile')]:
        req = dict(path='clip', scope=scope, stage=stage, pcm_sha256=client_worker.pcm_digest(pcm))
        result = client_worker.invoke(mode, engine, lambda: sync.append(1), req)
        check_output(mode, result['output'])
        if scope == 'endpoint':
            assert result['endpoint']['speech_end_ns'] is None
        if stage == 'profile':
            assert result['phases'] == events()
    assert len(seen) == 6 and len(sync) == 9
    aligned = dict(req, stage='timed', scope='endpoint', last_end_sample=len(pcm)-80)
    row = client_worker.invoke(mode, engine, lambda: None, aligned)
    assert row['start_ns'] - row['endpoint']['speech_end_ns'] >= 80 * 62500
    with pytest.raises(ValueError, match='unequal PCM'):
        client_worker.invoke(mode, engine, lambda: None, dict(req, scope='pcm', pcm_sha256='wrong'))


def test_failed_preflight_records_failure_and_never_opens_corpus(tmp_path, monkeypatch):
    def blocked(*args, **kwargs):
        raise subprocess.TimeoutExpired('preflight', 1)
    monkeypatch.setattr(client_study.subprocess, 'run', blocked)
    monkeypatch.setattr(client_study, 'clips', lambda *_: pytest.fail('access before qualification'))
    out = tmp_path / 'study'
    with pytest.raises(subprocess.TimeoutExpired):
        client_study.run_study(tmp_path, out, 'evaluate')
    state = read_json(out / 'evidence.json')
    assert state['status'] == 'FAIL' and 'TimeoutExpired' in state['error'] and not state['pcm']
    with pytest.raises(FileExistsError):
        client_study.run_study(tmp_path, out, 'evaluate')
    with pytest.raises(ValueError):
        client_study.finish(out, state)


def debug_fixture():
    """Synthetic complete schedule, never written outside pytest's temporary directory."""
    clips = cases('debug')
    build = dict(device='fixture', revision='a', binary_sha256='b', plan={}, role='release', preset='portable')
    proof = dict(live=build, oracle={c: ['We', [492, TOKENS['eot']], 'eot'] for c in clips},
                 bridge={c: dict(hybrid=[492], stock=[492]) for c in clips})
    pcm = dict.fromkeys(clips, 'pcm')
    rows = []
    sample = dict(used_mib=1, compute_processes=2, sm_mhz=2000, mem_mhz=15000, temp_c=50, power_w=200)
    for launch, block in blocks('debug', clips):
        for req in [*(cold_request(n, block) for n in launch), *block]:
            name, cid = req['mode'], req['clip_id']
            output = candidate(name) if name in ENCODERS else dict(output_ids=[492], text=' We',
                            stop_reason='unobservable', selected_ids=None, decisions=None, steps=None, truncated=None)
            t = len(rows) * 2_000_000
            row = dict(**req, output=output, clip_sha256=clips[cid]['sha256'], reference=clips[cid]['text'],
                       normalized_reference='we', normalized_text='we', pcm_sha256='pcm', start_ns=t,
                       end_ns=t+1_000_000, latency_ms=1., before=sample, after=sample)
            if req['stage'] == 'cold':
                meta = dict(mode=name, init_ms=1, init_excluding_checksums_ms=.5, digest_scans=[dict(ms=.5)],
                            build=build, modules=dict(torch=False, whisper=False, faster_whisper=name == 'wmk-ct2'),
                            compute_type='float16', max_length=448, options=FASTER if name == STOCK else direct_options(448))
                row.update(worker=meta, spawn_to_first_ms=2, string_file='We', string_pcm='We')
            if req['stage'] == 'profile':
                row['phases'] = events()
            if req['scope'] == 'endpoint':
                row['endpoint'] = dict(speech_end_ns=None, endpoint_ns=t, final_ns=t+2, receipt_ns=row['end_ns'])
            rows.append(row)
    return rows, proof, pcm


def test_offline_review_refuses_missing_extra_mutated_or_instrumented_rows(tmp_path):
    rows, proof, pcm = debug_fixture()
    path = tmp_path / 'debug.jsonl'

    def run(data):
        path.write_text(''.join(json.dumps(r)+'\n' for r in data))
        return review(path, 'debug', proof, pcm)

    result = run(rows)
    assert len(result['comparisons']) == 9 and len(result['cold']) == 10
    assert len(result['profile_medians']) == 2 and 'endpoint' in markdown(result)
    assert all(c['conservative_primary_gate'] is None for c in result['comparisons'])
    for damaged in (rows[:-1], rows + [rows[-1]], rows[1:]):
        with pytest.raises(ValueError):
            run(damaged)
    i = next(i for i, r in enumerate(rows) if r['scope'] == 'pcm' and r['stage'] == 'timed')
    for mutation in [dict(pcm_sha256='wrong'), dict(predecessor='fake'), dict(phases=events()),
                     dict(latency_ms=0), dict(output=dict(rows[i]['output'], text='changed'))]:
        with pytest.raises(ValueError):
            run([*rows[:i], dict(rows[i], **mutation), *rows[i+1:]])


def test_pair_scores_use_speakers_not_passes_or_file_wer_means():
    rows, _, _ = debug_fixture()
    group = defaultdict(lambda: defaultdict(list))
    _, left, right = PLAN['primary']
    clips = cases('debug')
    for i, cid in enumerate(clips):
        for mode in (left, right):
            row = deepcopy(next(r for r in rows if r['mode'] == mode and r['stage'] == 'timed'))
            ref = 'a b c' if i else 'a'
            row.update(normalized_reference=ref, normalized_text='' if mode == right and not i else ref, scope='file',
                       latency_ms=(i+1) * (4 if mode == left else 8))
            group[mode][cid] = [row] * 10
    result = contrast(tuple(PLAN['primary']), group, clips, 'test')
    assert result['metrics'][right]['words'] == 4 and result['metrics'][right]['errors'] == 1
    assert result['reduction_ci95'] == [.5, .5] and result['wer_delta_pp'] == -25
    assert result['conservative_primary_gate']
    for data in group[right].values():
        data[0]['before']['sm_mhz'] = 1000
    assert not contrast(tuple(PLAN['primary']), group, clips, 'test')['conservative_primary_gate']


def test_selected_graph_modes_are_explicit_and_rechecked():
    graph=dict(candidate(), mode='graph32', frontend='graph')
    for label in ('plain','prefill','not-an-application'):
        with pytest.raises(ValueError):
            check_output('wmk-openai',graph,selected_app=label)
    check_output('wmk-openai',graph,selected_app='all-graphs')
    check_output('wmk-openai',dict(graph,mode='full'),selected_app='prefill')
    with pytest.raises(ValueError):
        check_output('wmk-openai',candidate(),selected_app='all-graphs')
    check_output('wmk-ct2',candidate('wmk-ct2'),selected_app='all-graphs')
    with pytest.raises(ValueError):
        check_output('wmk-ct2',dict(candidate('wmk-ct2'),frontend='graph'),selected_app='prefill')
    spans = [e for e in events() if e['phase'] != 'cache_setup']
    with pytest.raises(ValueError):
        phase_totals(spans,2)
    assert phase_totals(spans,2,captured_prefill=True)==phase_totals(events(),2)
