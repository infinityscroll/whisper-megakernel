"""Only host orchestration and negative evidence checks; never CUDA results."""
from collections import Counter
import csv
import json
from itertools import pairwise, permutations, product
from threading import get_ident
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from bench.schedule_controls import SEED, assignment, orders, check_request, preflight, require_same
from bench.schedule_controls_counters import METRICS, collect, metrics
from wmk import schedules
from wmk.schedules import MODES, Slot, greedy, grouped


def test_original_modes_and_decision_budget_are_not_extended():
    from wmk.contract import ranges
    from wmk.trace import _SCHEDULE
    for mode in ('group8', 'graph32'):
        with pytest.raises(ValueError):
            ranges(mode)
        assert mode not in _SCHEDULE
    for ids, reason in (([50257], 'eot'), ([19, 5, 50257], 'eot'), ([31]*224, 'length')):
        actions = []
        def select(d):
            actions.append(('select', d))
            return ids[d]
        log = greedy(50257, select, lambda p: actions.append(('step', p)))
        assert log['selected_ids'] == ids and log['stop_reason'] == reason
        assert log['input_ids'] == ids[:-1]
        assert actions == [op for d in range(len(ids)-1) for op in [('select', d), ('step', d+4)]] + [
            ('select', len(ids)-1)]
        assert log['positions'] == list(range(4, len(ids)+3))


def test_four_nonoverlapping_eight_layer_submissions():
    state = NS(weights=NS(shape=NS(layers=32)), _range=Mock())
    out = object()
    assert grouped('token', 5, state, 'workspace', out, trace=True) is out
    assert [c.kwargs for c in state._range.call_args_list] == [
        dict(first=i, count=8, trace=True) for i in (0, 8, 16, 24)]
    assert all(c.args == ('token', 5, 'workspace', out) for c in state._range.call_args_list)
    state.weights.shape.layers = 31
    with pytest.raises(ValueError):
        grouped('token', 5, state, 'workspace', out)


def host_slot(monkeypatch):
    # Use a recording stub, not a simulated inference. Capturing must advance
    # a shadow host cursor. The device tensors are represented only by handles.
    class Graph:
        def capture_begin(self):
            self.recording = True
        def capture_end(self):
            self.recording = False
        def instantiate(self):
            assert not self.recording
        replay = Mock()

    slot = object.__new__(Slot)
    slot.thread, slot.stream = get_ident(), Mock()
    slot._cuda = NS(current_stream=lambda: slot.stream, is_current_stream_capturing=lambda: False,
                    CUDAGraph=lambda keep_graph: Graph())
    slot._plan = object()
    slot._owner = NS(shape=NS(capacity=448), params=(), plan=slot._plan)
    slot.state = NS(weights=slot._owner, position=4, first_layer=0, self_kv=Mock(), native_cross=Mock())
    slot.workspace = NS(hidden=Mock(), scratch=Mock(), capture=None)
    slot.raw, slot.scores, slot.token = Mock(), Mock(), Mock()
    slot._layout = slot._fingerprint()
    slot._ready, slot._graphs, slot.replays = False, {}, {}
    recorded = []
    def submit(token, p, state, workspace, raw):
        assert state is not slot.state and state.position == p
        assert state.self_kv is slot.state.self_kv and state.native_cross is slot.state.native_cross
        assert token is slot.token and workspace is slot.workspace and raw is slot.raw
        recorded.append(p)
        state.position += 1
    slot._direct = {'layerwise': submit}
    monkeypatch.setattr(schedules, 'kernel_count', lambda _: 32)
    return slot, recorded


def test_absolute_positions_not_a_replayed_fixed_prefix(monkeypatch):
    slot, recorded = host_slot(monkeypatch)
    info = slot.capture([4, 5, 447])
    assert info['nodes_by_position'] == {4: 32, 5: 32, 447: 32}
    assert recorded == [4, 4, 4, 4, 5, 447] and slot.state.position == 4
    for g in slot._graphs.values():
        g.replay = Mock()
    with pytest.raises(ValueError):
        slot.invoke('graph32', 4)  # no live request yet
    slot._ready = True
    slot.invoke('graph32', 4)
    for p in (4, 5.0, 6, 448):
        with pytest.raises(ValueError):
            slot.invoke('graph32', p)
    slot.invoke('graph32', 5)
    for p in (4, 5):
        slot._graphs[p].replay.assert_called_once_with()
    assert slot.replays == {4: 1, 5: 1, 447: 0} and slot.state.position == 6
    with pytest.raises(ValueError, match='no graph'):
        slot.invoke('graph32', 6)
    slot._graphs[447].replay.assert_not_called()
    assert len(recorded) == 6  # no direct fallback


@pytest.mark.parametrize('positions', [[], [4, 4], [3], [448], [4.0]])
def test_capture_bank_rejects_invalid_positions(monkeypatch, positions):
    slot, recorded = host_slot(monkeypatch)
    with pytest.raises(ValueError):
        slot.capture(positions)
    assert not recorded


def test_no_cursor_advance_on_replay_failure_or_rebinding(monkeypatch):
    slot, _ = host_slot(monkeypatch)
    slot.capture([4])
    slot._ready = True
    slot._graphs[4].replay = Mock(side_effect=RuntimeError('replay failed'))
    with pytest.raises(RuntimeError, match='replay failed'):
        slot.invoke('graph32', 4)
    assert slot.state.position == 4 and slot.replays[4] == 0
    with pytest.raises(ValueError):
        slot.invoke('graph32', 4)
    slot.raw = Mock()
    with pytest.raises(RuntimeError, match='storage'):
        slot.invoke('graph32', 4)
    slot._cuda.current_stream = lambda: object()
    with pytest.raises(RuntimeError, match='stream'):
        slot.invoke('graph32', 4)


@pytest.mark.parametrize('count,kind', [(32, 0), (31, 0), (33, 0), (32, 1)])
def test_graph_inspection_requires_kernel_nodes(monkeypatch, count, kind):
    def nodes(handle, out, n):
        n._obj.value = count
        return 0
    def node_type(node, v):
        v._obj.value = kind
        return 0
    monkeypatch.setattr(schedules.ct, 'CDLL', lambda _: NS(cudaGraphGetNodes=nodes, cudaGraphNodeGetType=node_type))
    graph = NS(raw_cuda_graph=lambda: 1)
    if (count, kind) == (32, 0):
        assert schedules.kernel_count(graph) == 32
    else:
        with pytest.raises(RuntimeError):
            schedules.kernel_count(graph)


def test_balanced_new_design_preserves_internal_predecessors():
    rows = list(orders(SEED))
    assert len(rows) == 8 and rows == list(orders(SEED)) and rows != list(orders(SEED+1))
    assert all(set(row) == set(MODES) for row in rows)
    assert Counter(pair for row in rows for pair in pairwise(row)) == dict.fromkeys(permutations(MODES, 2), 2)
    with_lead_in = Counter(pair for row in rows for pair in pairwise([row[0], *row]))
    assert with_lead_in == dict.fromkeys(product(MODES, repeat=2), 2)
    for col in zip(*rows):
        assert Counter(col) == dict.fromkeys(MODES, 2)


@pytest.mark.parametrize('ordered,waits', [(False, 482), (True, 321)])
def test_job_accounting_is_not_a_time_estimate(ordered, waits):
    attrs = dict(grid=51, threads=256, local_norm=ordered, fused_probabilities=ordered,
                 paired_down=ordered, key_tile=ordered)
    model = assignment(attrs, 447)
    assert model['grid_sync_calls'] == dict(full=waits, group8=waits-3, layerwise=waits-31, graph32=waits-31)
    jobs = model['jobs_to_ctas_per_invocation']
    assert all(sum(hist.values()) == 51 for hist in jobs.values())
    def total(name):
        return sum(k*v for k, v in jobs[name].items())
    assert total('self_score_keys') == 20*448
    assert total('cross_score_tiles') == 20*(188 if ordered else 1500)
    assert total('vocabulary_rows') == 51866 and total('mlp_down_rows') == 1280
    assert model['logical_bytes_per_step']['cross_k'] == 122880000


def test_explicit_development_cannot_enter_a_release_gate(monkeypatch):
    monkeypatch.setenv('WMK_PRESET', 'ordered')
    monkeypatch.setenv('WMK_ROLE', 'development')
    check_request(NS(role='development', preset='ordered', portable_run=None))
    with pytest.raises(ValueError, match='WMK_ROLE'):
        check_request(NS(role='release', preset='ordered', portable_run='earlier'))
    with pytest.raises(ValueError, match='portable-run'):
        check_request(NS(role='development', preset='ordered', portable_run='earlier'))
    monkeypatch.setenv('WMK_PRESET', 'portable')
    with pytest.raises(ValueError, match='unsupported'):
        check_request(NS(role='development', preset='portable', portable_run=None))


def test_no_unqualified_ordered_or_relabelled_results(monkeypatch):
    monkeypatch.setenv('WMK_ROLE', 'release')
    monkeypatch.setenv('WMK_PRESET', 'ordered')
    with pytest.raises(ValueError, match='portable-run'):
        preflight(NS(role='release', preset='ordered', portable_run=None), {})
    with pytest.raises(ValueError, match='WMK_PRESET'):
        preflight(NS(role='release', preset='portable', portable_run=None), {})
    with pytest.raises(ValueError):
        require_same({'binary_sha256': 'a'}, {'binary_sha256': 'b'}, ['binary_sha256'])


@pytest.mark.parametrize('value,rows', [('1,456', 1), ('NaN', 1), ('N/A', 1), ('2', 2), ('2', 0)])
def test_missing_or_ambiguous_ncu_counters(tmp_path, value, rows):
    path = tmp_path/'counters.csv'
    with path.open('w', newline='') as fp:
        writer = csv.writer(fp)
        writer.writerow(['Kernel Name', *METRICS])
        writer.writerow(['', *(['byte']*len(METRICS))])
        for _ in range(rows):
            writer.writerow(['wmk::wmk_decoder_range<1280,64>', *([value]*len(METRICS))])
    if value == '1,456':
        assert metrics(path) == dict.fromkeys(METRICS, 1456.)
    else:
        with pytest.raises(ValueError):
            metrics(path)


def test_four_counter_positions_cannot_mix_builds_or_hide_synthetic_continuation(tmp_path):
    for p in (4, 32, 128, 447):
        log = dict(task='probe', probe=p, status='PASS', driver='stub', device='stub', role='development',
                   visible_gpus=1, compute_capability=[12, 0], preset='ordered', revision='stub', binary_sha256='a',
                   harness_sha256={}, gates={}, portable_gates=None, clips={}, replay_indexes={},
                   fixed_checks=[dict(p=p, forced=p >= 128, clip_id='stub', oracle={'failed': []})])
        stem = tmp_path/f'p{p}'
        stem.with_suffix('.json').write_text(json.dumps(log))
        stem.with_suffix('.ncu-rep').write_text('synthetic fixture only')
        with stem.with_suffix('.csv').open('w', newline='') as f:
            csv.writer(f).writerows([['Kernel Name', *METRICS], ['wmk_decoder_range', *([1]*len(METRICS))]])
    assert [r['p'] for r in collect(tmp_path)['captures']] == [4, 32, 128, 447]
    last = stem.with_suffix('.json')
    last.write_text(json.dumps(dict(log, binary_sha256='b')))
    with pytest.raises(ValueError, match='mixed'):
        collect(tmp_path)
    log['fixed_checks'][0]['forced'] = False
    last.write_text(json.dumps(log))
    with pytest.raises(ValueError, match='447'):
        collect(tmp_path)
