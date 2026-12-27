"""Device half of the schedule diagnostic. Called only after the original gates."""
from dataclasses import dataclass
from hashlib import sha256
from statistics import median
from time import perf_counter_ns

import torch
import whisper

from wmk.contract import MODELS, ROOT, SPEC, clips, read_json, sha, write_json
from wmk.inference import Pipeline, Phases, items, mark, mel_for_file
from wmk.models import OPENAI, verified
from wmk.replay import Replays, compare, error
from wmk.runtime import State
from wmk.schedules import MODES, Slot, graph_kinds, greedy
from .benchmark import Telemetry, wall
from .golden import array
from .schedule_controls import SEED, assignment, orders, require_same


@dataclass
class Replay:
    clip_id: str
    state: State
    ref: dict

    @property
    def label(self):
        return dict(clip_id=self.clip_id, p=self.state.position, forced=bool(self.ref['forced']))

    def restore(self, slot, *, poison=False):
        slot.restore(self.state, token=int(self.ref['prefix'][-1]), poison=poison)


def replays(args, result, pipe, cases):
    result['replay_indexes'] = {}
    for clip, _ in cases:
        key = clip['id']
        store = Replays(args.run/'replays', key)
        meta = read_json(store.index)['source']
        require_same(meta, result)
        digest = sha(store.index)
        if (meta['clip_sha256'] != clip['sha256'] or meta['clip_id'] != key or meta['sdpa'] is not False
                or meta['prompt'] != pipe.ids['prompt'] or meta['split'] != 'debug'
                or digest != read_json(args.run/f'golden-{key}.json')['index_sha256']):
            raise ValueError('wrong teacher or debug replay')
        result['replay_indexes'][key] = digest
        cross = torch.as_tensor(store.read('common')['cross'], device='cuda')
        for p in [args.probe] if args.probe else SPEC['positions']:
            ref = store.read(p)
            if (len(ref['prefix']) != p+1 or list(ref['prefix'][:4]) != pipe.ids['prompt']
                    or ref['prior'].shape != (32, 2, p, 1280) or (p >= 227 and not ref['forced'])):
                raise ValueError('invalid prefix or unlabelled synthetic continuation')
            prior = torch.as_tensor(ref['prior'], device='cuda')
            yield Replay(key, State(pipe.weights, prior, cross, p), ref)


def exact(a, b, name):
    if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a.view(torch.uint8), b.view(torch.uint8)):
        raise AssertionError(f'bit mismatch: {name}')


def observed_step(slot, mode, p):
    """Audit outside profiled/timed regions, including this exact graph executable."""
    kv = slot.state.self_kv
    before = kv.clone()
    token = slot.token.clone()
    work = slot.workspace
    for buf in (slot.raw, work.hidden, work.scratch, work.capture):
        if buf is not None:
            buf.fill_(torch.nan)
    slot.invoke(mode, p)
    exact(before[:, :, :p], kv[:, :, :p], 'prior self KV')
    exact(before[:, :, p+1:], kv[:, :, p+1:], 'future self KV')
    exact(token, slot.token, 'input token')
    exact(slot.raw, slot.raw.half().float(), 'rounded FP32 scores')
    row = dict(raw=slot.raw.clone(), k=kv[:, 0, p].clone(), v=kv[:, 1, p].clone(), last=work.hidden.clone())
    if work.capture is not None:
        row['hidden'] = work.capture.clone()
        exact(work.hidden, work.capture[-1], 'final hidden vector')
    if any(not bool(x.isfinite().all()) for x in row.values()):
        raise FloatingPointError(f'{mode}: nonfinite state or unwritten output at p={p}')
    slot.check_guards()
    return row


def check_cross(slot, source):
    for i, name in enumerate(('cross K', 'cross V')):
        exact(slot.state.native_cross[:, i], source.native_cross[:, i], name)


def check_rows(rows, reference, mode):
    for i, (row, base) in enumerate(zip(rows, reference, strict=True)):
        for k, value in row.items():
            exact(value, base[k], f'{mode} row {i} {k}')


def select(pipe, slot, d, *, phases=None, trace=False):
    with mark(f'filter:{d}', trace, phases):
        pipe.filter(slot.raw, slot.scores, d == 0)
    with mark(f'select:{d}', trace, phases):
        torch.argmax(slot.scores, dim=0, keepdim=True, out=slot.token)
        with mark('stop_wait', phases=phases):
            return slot.token.item()


def fixed_gate(pipe, case, slots, modes, result):
    baseline = None
    p = case.state.position
    for mode in modes:
        for slot in slots:  # observed full first, then timeable full and the controls
            case.restore(slot, poison=True)
            row = observed_step(slot, mode, p)
            check_cross(slot, case.state)
            expected, _ = pipe.check_decision(slot.raw, case.ref['prefix'].tolist())
            got = select(pipe, slot, 1)
            row['filtered'] = slot.scores.clone()
            if baseline is None:
                baseline = row
                candidate = dict(raw=array(row['raw']), hidden=array(row['hidden']), selected=got,
                                 updated=array(torch.stack([row['k'], row['v']], dim=1)))
                oracle = compare(candidate, case.ref, read_json(ROOT/'tests/tolerances.json')['real'])
                result['fixed_checks'].append(dict(**case.label, selected=got, oracle=oracle,
                    raw_sha256=sha256(candidate['raw'].tobytes()).hexdigest(),
                    k=error(candidate['updated'][:, 0], case.ref['updated'][:, 0]),
                    v=error(candidate['updated'][:, 1], case.ref['updated'][:, 1])))
                if oracle['failed']:
                    raise AssertionError(f'{case.label}: original replay gates failed {oracle["failed"]}')
            check_rows([row], [baseline], mode)
            if got != expected or got != result['fixed_checks'][-1]['selected']:
                raise AssertionError('filtered singleton decision changed')
    return baseline


def chain(pipe, slot, mode, *, rows=None, phases=None, trace=False):
    history = pipe.ids['prompt'].copy()

    def decision(d):
        token = select(pipe, slot, d, phases=phases, trace=trace)
        if rows is not None:
            if d == 0:
                if not bool(slot.raw.isfinite().all()):
                    raise FloatingPointError('nonfinite prefill logits')
                rows.append(dict(raw=slot.raw.clone()))
            rows[d]['filtered'] = slot.scores.clone()
            if token != pipe.check_decision(slot.raw, history)[0]:
                raise AssertionError(f'{mode} decision {d}: filter or argmax mismatch')
            history.append(token)
        return token

    def consume(p):
        if rows is not None:
            rows.append(observed_step(slot, mode, p))
        else:
            with mark(f'decoder_step:{p-4}', trace, phases):
                slot.invoke(mode, p, trace=trace)

    eot = pipe.ids['eot']
    log = greedy(eot, decision, consume)
    if slot.state.position != 4 + log['steps']:
        raise AssertionError('decoder advanced past stop or lost a step')
    log['text'] = pipe.tokenizer.decode([t for t in log['selected_ids'] if t != eot]).strip()
    return log


def prepare(pipe, path):
    def clean():
        if any(m._forward_hooks for group in items(pipe.model) for m in group):
            raise RuntimeError('live KV hook outside prefill')
    clean()
    req = pipe.prepare(path)
    req.close()
    clean()
    return req.state, req.raw


def chain_gate(pipe, slots, key, seed, expected, modes):
    source, raw = seed
    baseline = None
    for mode in modes:
        for slot in slots:
            slot.restore(source, raw=raw, poison=True)
            rows = []
            log = chain(pipe, slot, mode, rows=rows)
            check_cross(slot, source)
            if any(expected[k] != v for k, v in log.items()):
                raise AssertionError(f'{key} {mode}: ID, stop, position or text drift')
            if baseline is None:
                baseline = rows
            check_rows(rows, baseline, mode)
    return log


class Encoded(Pipeline):
    """Use the very same prefill and hook cleanup with already-encoded features."""
    def _features(self, features, phases):
        return features


def encoder_check(pipe, cases, expected, result):
    """Separate feasibility check, not a timed arm or an encoder change in the client."""
    result.update(stage='encoder capture', scope='fixed OpenAI encoder parity only', encoder_checks=[])
    mels = {clip['id']: mel_for_file(path)[None] for clip, path in cases}
    static = next(iter(mels.values())).clone()
    if static.shape != (1, 128, 3000) or static.dtype != torch.float16:
        raise ValueError('wrong static encoder input')
    for _ in range(3):
        pipe.model.encoder(static)
    torch.cuda.synchronize()
    t0 = perf_counter_ns()
    graph = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        output = pipe.model.encoder(static)
    result['encoder_nodes'] = graph_kinds(graph)
    if not result['encoder_nodes'].get('kernel'):
        raise RuntimeError('empty encoder graph')
    graph.instantiate()
    torch.cuda.synchronize()
    result['capture_inspect_instantiate_ms'] = (perf_counter_ns()-t0)/1e6
    result['stage'] = 'encoder replay parity'
    slot = Slot(pipe.weights, observe=True)
    for key in [*mels, next(iter(mels))]:
        eager = pipe.model.encoder(mels[key])
        static.copy_(mels[key])
        graph.replay()
        exact(output, eager, 'encoded features')
        reference, raw = prepare(pipe, eager)
        trial, got = prepare(pipe, output)
        exact(raw, got, 'prompt raw')
        for index, name in enumerate(('K', 'V')):
            exact(reference.self_kv[:, index, :4], trial.self_kv[:, index, :4], 'prompt '+name)
            exact(reference.native_cross[:, index], trial.native_cross[:, index], 'cross '+name)
        rows = []
        slot.restore(reference, raw=raw, poison=True)
        log = chain(pipe, slot, 'full', rows=rows)
        slot.restore(trial, raw=got, poison=True)
        observed = []
        if chain(pipe, slot, 'full', rows=observed) != log or any(expected[key][k] != v for k, v in log.items()):
            raise AssertionError('encoder replay changed ID, text or termination')
        check_rows(observed, rows, 'encoder replay')
        result['encoder_checks'].append(dict(clip_id=key, stage_d2d_bytes=static.nbytes, **log))


def profiled(fn):
    torch.cuda.synchronize()
    torch.cuda.profiler.start()
    try:
        value = fn()
        torch.cuda.synchronize()
        return value
    finally:
        torch.cuda.profiler.stop()


def check_single(slot, case, expected):
    p = case.state.position
    exact(slot.raw, expected['raw'], 'fixed raw')
    exact(slot.state.self_kv[:, 0, p], expected['k'], 'fixed K')
    exact(slot.state.self_kv[:, 1, p], expected['v'], 'fixed V')
    slot.check_guards()


def measure(pipe, slot, chains, fixed, result):
    """Independent, unprofiled pass. No events or audits inside chain wall measurements."""
    telemetry = Telemetry()
    result.update(samples=[], lead_ins=[], warm_phases={}, medians={})
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    end.synchronize()
    for index, (key, (source, raw)) in enumerate(chains.items()):
        expected = result['chains'][key]
        phases = result['warm_phases'][key] = {}
        for mode in MODES:
            slot.restore(source, raw=raw)
            events = Phases()
            if chain(pipe, slot, mode, phases=events) != expected:
                raise AssertionError('warm output drift')
            phases[mode] = events.report()
        def run(mode):
            before = telemetry.read()
            _, restore = wall(lambda: slot.restore(source, raw=raw))
            log, ms = wall(lambda: chain(pipe, slot, mode))
            after = telemetry.read()
            if log != expected:
                raise AssertionError('measured ID, stop or text drift')
            return dict(restore_ms=restore, decode_ms=ms, before=before, after=after)
        sample(result, dict(clip_id=key, kind='chain'), index, run, 'decode_ms')
    for index, (case, expected) in enumerate(fixed):
        def one(mode):
            case.restore(slot)
            slot.stream.synchronize()
            t = perf_counter_ns()
            start.record()
            slot.invoke(mode, case.state.position)
            end.record()
            end.synchronize()
            us = (perf_counter_ns() - t) / 1e3
            event_us = 1000*start.elapsed_time(end)
            if not event_us > 0 or us <= 0:
                raise RuntimeError('invalid fixed-step timing')
            check_single(slot, case, expected)
            return dict(stream_us=event_us, wall_us=us)
        for mode in MODES:
            one(mode)
        sample(result, dict(**case.label, kind='fixed'), index+len(chains), one, 'stream_us')


def sample(result, label, index, fn, metric):
    samples = {mode: [] for mode in MODES}
    for rep, row in enumerate(orders(SEED+index)):
        # Real lead-in, kept separate. Each measured arm follows *each* arm
        # (including itself) twice, even at row boundaries.
        previous = row[0]
        result['lead_ins'].append(dict(**label, rep=rep, mode=previous, **fn(previous)))
        for order, mode in enumerate(row):
            value = fn(mode)
            samples[mode].append(value[metric])
            result['samples'].append(dict(**label, rep=rep, order=order, mode=mode,
                                          predecessor=previous, **value))
            previous = mode
    tag = f"{label['clip_id']}:{label.get('p', 'chain')}:{metric}"
    result['medians'][tag] = {m: median(v) for m, v in samples.items()}
    print(tag, result['medians'][tag], flush=True)


def memory():
    free, total = torch.cuda.mem_get_info()
    peak = torch.cuda.max_memory_allocated()
    if max(peak, total-free) > read_json(ROOT/'manifests/gpu.json')['device_budget_gib'] * 2**30:
        raise MemoryError('desktop memory budget exceeded')
    return dict(torch_peak_bytes=peak, torch_reserved_peak_bytes=torch.cuda.max_memory_reserved(),
                device_used_now_bytes=total-free)


@torch.inference_mode()
def execute(args, result):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        try:
            experiment(args, result)
        finally:
            side.synchronize()
    result['memory_end'] = memory()


def experiment(args, result):
    result['stage'] = 'initialize'
    torch.cuda.reset_peak_memory_stats()
    # Same verified local checkpoint and operations as models.load_openai, with
    # separate cold boundaries so hashing is neither omitted nor done twice.
    path, result['verify_ms'] = wall(lambda: verified(OPENAI, MODELS['openai']['sha256']))
    model, result['load_ms'] = wall(lambda: whisper.load_model(path, device='cpu').eval().to('cuda'))
    d = model.dims
    if (d.n_text_state, d.n_text_layer, d.n_text_head, d.n_text_ctx, d.n_audio_ctx, d.n_vocab,
            d.n_mels, model.num_languages) != (1280, 32, 20, 448, 1500, 51866, 128, 100):
        raise ValueError('not multilingual large-v3')
    pipeline = Encoded if args.encoder else Pipeline
    pipe, result['pack_and_pipeline_ms'] = wall(lambda: pipeline(model))
    if pipe.weights.plan.attributes() != result['plan']:
        raise ValueError('loaded pipeline plan drift')
    cases = list(clips('debug'))
    if args.probe:
        cases = cases[1:2]  # same clip as bench.device_profile
    elif args.trace:
        cases = cases[:1]
    result.update(fixed_checks=[], chains={}, clips={c['id']: c['sha256'] for c, _ in cases})
    qualified = read_json(args.run/'correctness.json')['clips']
    expected = {}
    for clip, _ in cases:
        key = clip['id']
        expected[key], = [r for r in qualified[key]['audio'] if r['mode'] == 'full' and r['attention'] == 'stock']
    if args.encoder:
        return encoder_check(pipe, cases, expected, result)
    slots, result['slots_ms'] = wall(lambda: [Slot(pipe.weights, observe=True), Slot(pipe.weights)])
    slot = slots[-1]
    modes = ('full',) if args.probe else MODES
    if not args.probe:
        result['stage'] = 'capture'
        positions = sorted(set(SPEC['positions']).union(*(row['positions'] for row in expected.values())))
        result['captures'] = {label: s.capture(positions) for label, s in zip(('observed', 'plain'), slots)}
        result['memory_after_capture'] = memory()
    result['stage'] = 'fixed replay gate'
    fixed = [(case, fixed_gate(pipe, case, slots, modes, result)) for case in replays(args, result, pipe, cases)]
    if args.probe:
        result['stage'] = 'counters'
        (case, ref), = fixed
        result['source_model_not_measurement'] = assignment(result['plan'], args.probe)
        for _ in range(5):
            case.restore(slot)
            slot.invoke('full', args.probe)
        case.restore(slot)
        profiled(lambda: slot.invoke('full', args.probe))
        check_single(slot, case, ref)
        check_cross(slot, case.state)
        return
    result['stage'] = 'own-cache gate'
    chains = {}
    result['file_through_prefill_ms'] = {}
    for clip, path in cases:
        key = clip['id']
        chains[key], result['file_through_prefill_ms'][key] = wall(lambda: prepare(pipe, path))
        result['chains'][key] = chain_gate(pipe, slots, key, chains[key], expected[key], modes)
    key = cases[0][0]['id']
    if len(cases) > 1:  # A-B-A on the same pointers, graphs and weights
        chain_gate(pipe, slots, key, chains[key], expected[key], modes)
    result['validated_schedules'] = modes
    result['parity_replays'] = slot.replays.copy()
    if not all(slot.replays.values()):
        raise AssertionError('an unvalidated graph would enter timing')
    result['memory_after_checks'] = memory()
    write_json(args.out, result)
    if args.trace:
        result['stage'] = 'node trace'
        source, initial = chains[key]
        slot.restore(source, raw=initial)
        log = profiled(lambda: chain(pipe, slot, args.trace, trace=True))
        if log != result['chains'][key]:
            raise AssertionError('profiled chain drift')
    else:
        result['stage'] = 'measurement'
        measure(pipe, slot, chains, fixed, result)
    result['total_replays'] = slot.replays
