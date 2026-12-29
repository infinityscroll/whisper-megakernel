"""Opt-in, two-clip development diagnostic. Not a release check or a WER study."""
import argparse
from copy import copy
from hashlib import sha256
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import random
from statistics import median
import sys
from time import perf_counter_ns


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def sibling(name):
    # Works with -P (run) and -BS (offline); never resolve a third-party 'build'.
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


s = sibling('synth')
build = sibling('build')
encoded, digest = s.encoded, s.digest
SCREEN = ('run.json', 'summary.json', 'SHA256SUMS')
BLOCKS, SEED, DRAWS = 12, 290418, 4096
DEBUG = ('174-84280-0009', '1673-143396-0006')
PCM = ('3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086',
       '2b366761d08ef6fe579a8d604a414f12e2bbe63fb4727f847d545c5f9262f3d8')
MANIFESTS = {'audio.json': '7dbba1fceb3bccea9f6a648068b0ba10995dd0d2ee89cbee4de6a68aa783164b',
             'experiment.json': '3939945cfd642e8715baf0cc337d179b0ac18caca8e0992b67a17c9474e6ce73',
             'models.json': '902937852e27b7c65e4db738af1589f82b12bb03f0eb888b9e9f4aec34cc431b',
             'source-hashes.json': '30eb83dd69e0ead464de765a59051576bcdb9affb7c5f645e78abfb325b4cf02',
             'tokens.json': '78a376321bcf5cca8bcd68c7fc1e0d4d792df7be748d56deda00cc4b1e71f149'}
ASSETS = {'whisper/audio.py': '36ed287b2de3eaf40207cd2a44a8d45d57ea5c212a39df07401d4fcb4d5a5a1a',
          'whisper/assets/mel_filters.npz': '7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c',
          'whisper/tokenizer.py': '3b48e361a7e95b4ec0356ca6d72bba635778aa10269153136ee7bc34cae30b85',
          'whisper/assets/multilingual.tiktoken': 'b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126'}
VERSIONS = {'openai-whisper': '20250625', 'numpy': '2.2.6', 'av': '15.1.0',
            'numba': '0.68.1', 'llvmlite': '0.50.0', 'tiktoken': '0.11.0'}
ENV = dict(WMK_ROLE='development', WMK_PRESET='ordered', OMP_NUM_THREADS='1',
           OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
FIELDS = {'features', 'prompt_kv', 'cross_kv', 'native_cross', 'raw_logits', 'hidden', 'layers', 'k', 'v'}


class Rejected(ValueError):
    """Messages here contain only fixed labels, never caller data or private paths."""


def require(ok, label):
    if not ok:
        raise Rejected(label)


def manifest(name):
    data = (ROOT/'manifests'/name).read_bytes()
    require(digest(data) == MANIFESTS[name], 'changed manifest: '+name)
    return json.loads(data)


def protocol():
    for name in MANIFESTS:
        manifest(name)
    modules = ['audio', 'contract', 'environment', 'inference', 'models', 'options', 'runtime',
               'short_mel', 'transcriber']
    paths = [ROOT/'python/wmk'/(m+'.py') for m in modules] + [HERE/(m+'.py') for m in
             ('speech', 'synth', 'build')] + [HERE.parent/'mel_exact'/(m+'.py') for m in ('frontend', 'probe')]
    sources = {p.relative_to(ROOT).as_posix(): digest(p.read_bytes()) for p in paths}
    return dict(kind='development-two-files-not-release', source_sha256=sources, manifests=MANIFESTS,
                checkpoint_sha256=manifest('models.json')['openai']['sha256'], stack=s.STACK,
                environment=ENV, versions=VERSIONS, debug=list(DEBUG), blocks=BLOCKS, seed=SEED,
                bootstrap=DRAWS, clock='perf_counter_ns', mode='full', threads=1)


def select(raw, summary):
    """Inputs already certified by synth.read. Never rank on speech timings."""
    require(not summary['smoke'] and len(summary['rounds']) == 2, 'need both full synthetic rounds')
    trials = {}
    for name in summary['eligible'][1:]:
        ratios = []
        for batch in raw['rounds']:
            visits = {(v['block'], v['p'], v['arm']): v['ms'] for v in batch['visits']}
            ratios.append({str(p): median(visits[b,p,name]/visits[b,p,'base'] for b in range(s.BLOCKS))
                           for p in s.POSITIONS})
        # Test the median paired ratio directly, including the exact 101/100 boundary.
        guard = all(ratio <= 1.01 for r in ratios for ratio in r.values())
        by_position = [{pos: 100*(1-v) for pos, v in r.items()} for r in ratios]
        floor = min(r[name]['median_reduction_pct'] for r in summary['rounds'])
        lower = min(r[name]['paired_95_pct'][0] for r in summary['rounds'])
        trials[name] = dict(position_median_reduction_pct=by_position, position_guard=guard,
                            min_median_reduction_pct=floor, min_lower_pct=lower,
                            repeatable_screen=guard and floor >= 1 and lower > 0)
    require(trials, 'no parity-qualified trial')
    pool = [n for n in trials if trials[n]['position_guard']]
    chosen = min(pool or trials, key=lambda n: (-trials[n]['min_median_reduction_pct'], n))
    label = 'selected' if trials[chosen]['repeatable_screen'] else 'rejected_diagnostic'
    return dict(trials=trials, measured=chosen, label=label)


def screen(path, root=None):
    require(not (path/'incomplete.json').exists(), 'incomplete synthetic run')
    files = {k: (path/k).read_bytes() for k in SCREEN}
    result = s.read(path, root)
    require(all((path/k).read_bytes() == v for k, v in files.items()), 'screen changed')
    raw = json.loads(files['run.json'])
    manifest = json.loads(raw['manifest_json'])
    require(manifest['base'] == build.ORIGINAL == manifest['arms']['base']['source']
            and manifest['ordered'] == build.ORDERED and set(raw['arms']) <= set(build.ARMS), 'not build.py ordered')
    for n in raw['arms']:
        record = manifest['arms'][n]
        require(record['arm'] == n and record['spill_free'] is True, 'wrong build arm')
        s.digests(record['source'], build.ORIGINAL)
    return raw, select(raw, result), {k: digest(v) for k, v in files.items()}


def arms(choice):
    label = choice['label']
    return ('base_short', label+'_short', 'base_candidate', label+'_candidate')


def schedule(names):
    # Williams square: each rank and each directed adjacent pair once per quartet per clip.
    rng = random.Random(SEED)
    for start in range(0, BLOCKS, 4):
        order = rng.sample(names, 4)
        for j, k in enumerate(rng.sample(range(4), 4)):
            for clip in (DEBUG[::-1] if j % 2 else DEBUG):
                offset = DEBUG.index(clip)
                for x in (0, 1, 3, 2):
                    yield start+j, clip, order[(k+offset+x) % 4]


def statistics(times, names):
    by_arm = {a: [sum(times[b, c, a] for c in DEBUG)/2e6 for b in range(BLOCKS)] for a in names}
    medians = {a: {c: median(times[b, c, a] for b in range(BLOCKS))/1e6 for c in DEBUG} for a in names}
    contrasts = {}
    for a, b in [(1, 0), (3, 2), (2, 0), (3, 1), (3, 0)]:
        trial, base = names[a], names[b]
        delta = [100*(1-x/y) for x, y in zip(by_arm[trial], by_arm[base])]
        rng = random.Random(SEED+1)
        draws = sorted(median(rng.choices(delta, k=BLOCKS)) for _ in range(DRAWS))
        interval = [draws[DRAWS//40], draws[-1-DRAWS//40]]
        contrasts[trial+'_vs_'+base] = dict(block_reduction_pct=delta, median_reduction_pct=median(delta),
                                            paired_95_pct=interval,
                                            clears_descriptive_floor=median(delta) >= 1 and interval[0] > 0)
    return dict(clip_median_ms=medians, two_file_block_mean_ms=by_arm, contrasts=contrasts)


def check_gate(gate):
    rows = [r for r in manifest('audio.json')['clips'] if r['split'] == 'debug']
    require(tuple(r['id'] for r in rows) == DEBUG, 'wrong debug clips')
    clips = {r['id']: dict(samples=r['samples'], flac_sha256=r['sha256'], pcm_sha256=h)
             for r, h in zip(rows, PCM, strict=True)}
    counts = {**dict.fromkeys(DEBUG, 1), 'silence': 8, 'last-impulse': 8, 'both-ends': 8, 'noise': 320,
              'late-peak': 64, 'gain': 5, 'signed-zero': 1, 'strided': 1, 'reversed': 1, 'readonly': 1}
    key = 'pcm_fp32_fp16_sha256'
    s.digests({key: gate[key]}, [key])  # CPU oracle bytes can differ between machines.
    require(encoded(gate) == encoded(dict(matched=419, counts=counts, seed=20261227, debug=clips,
                                          pcm_fp32_fp16_sha256=gate[key])), 'incomplete or wrong CPU gate')


def audit(doc, synthetic, choice, hashes):
    require(set(doc) == {'protocol', 'screen_sha256', 'choice', 'gate', 'metadata', 'plans', 'packed_sha256',
                         'replay', 'warmup', 'visits', 'peak_reserved_bytes'}, 'speech fields')
    require(encoded(doc['protocol']) == encoded(protocol()) and encoded(doc['choice']) == encoded(choice)
            and doc['screen_sha256'] == hashes, 'protocol, selection or screen drift')
    check_gate(doc['gate'])
    meta = doc['metadata']
    require(set(meta) == {'revision_sha256', 'assets_sha256', 'cpu_capability'}
            and meta['assets_sha256'] == ASSETS and meta['cpu_capability'] in ('AVX512', 'AVX2', 'DEFAULT'),
            'wrong metadata')
    s.digests({'revision': meta['revision_sha256']}, ['revision'])
    s.digests(doc['packed_sha256'], s.INPUTS[:5])
    require(type(doc['peak_reserved_bytes']) is int and doc['peak_reserved_bytes'] > 0, 'invalid peak')
    for n in ('base', choice['measured']):
        expected = dict(attributes=synthetic['attributes'][n], binary_sha256=synthetic['binary_sha256'][n])
        require(encoded(doc['plans'][n]) == encoded(expected), 'unscreened plan')
    require(len(doc['plans']) == 2, 'extra plan')
    names = arms(choice)
    refs = {}
    pairs = [(clip, n) for clip in DEBUG for n in names]
    for (clip, name), row in zip(pairs, doc['replay'], strict=True):
        result = row['result']
        count = result['decisions']
        require(type(count) is int and 2 <= count <= 224, 'bad decision count')
        s.digests(result['sha256'], ['selected_ids', 'text'])
        require(encoded(result) == encoded(dict(decisions=count, steps=count-1, scalar_stop_checks=count,
                                                stop_reason='eot', sha256=result['sha256'])), 'stop mismatch')
        s.digests(row['tensors'], FIELDS)
        ref = refs.setdefault(clip, dict(result=result, tensors=row['tensors']))
        require(encoded(row) == encoded(dict(clip=clip, arm=name, **ref)), 'replay changed')
    require(refs[DEBUG[0]]['tensors']['features'] != refs[DEBUG[1]]['tensors']['features'], 'stale clip')
    for (clip, name), row in zip(pairs, doc['warmup'], strict=True):
        require(encoded(row) == encoded(dict(clip=clip, arm=name, result=refs[clip]['result'])), 'warmup changed')
    times = {}
    for (b, clip, name), row in zip(schedule(names), doc['visits'], strict=True):
        ns = row['ns']
        require(type(ns) is int and ns > 0 and encoded(row) == encoded(dict(block=b, clip=clip, arm=name,
                result=refs[clip]['result'], ns=ns)), 'timed decision, clock or visit order changed')
        times[b, clip, name] = ns
    return dict(scope='development diagnostic only; not primary, WER, or an independent speed claim',
                screen_sha256=hashes, selection=choice, arms=names, files=len(times),
                checks={c: r['result'] for c, r in refs.items()}, **statistics(times, names))


def check(out, root=None, original=None):
    require(not (out/'incomplete.json').exists(), 'incomplete speech run')
    inputs = screen(out/'screen', root)
    if original is not None:
        require(not (original/'incomplete.json').exists() and
                all((original/k).read_bytes() == (out/'screen'/k).read_bytes() for k in SCREEN),
                'not the supplied synthetic receipt')
    files = {k: (out/k).read_bytes() for k in SCREEN[:2]}
    require((out/'SHA256SUMS').read_bytes() == s.sums(files), 'speech checksum')
    doc = json.loads(files['run.json'])
    require(encoded(doc) == files['run.json'], 'noncanonical speech log')
    result = audit(doc, *inputs)
    require(encoded(result) == files['summary.json'], 'stale speech summary')
    return result


# Everything below here is execution only. No device or ASR dependency for --check.
def fingerprint(x):
    h = sha256()
    for piece in x.contiguous().view(-1).split((32 << 20)//x.element_size()):
        h.update(memoryview(piece.detach().cpu().numpy()).cast('B'))
    return h.hexdigest()


def exact(t, x, y, label):
    require(x.shape == y.shape and x.dtype == y.dtype and t.equal(x.view(t.uint8), y.view(t.uint8)),
            'byte mismatch: '+label)


def decisions(pipe, row, ref=None):
    from wmk.contract import Decisions
    log = Decisions(pipe.ids['eot'])
    for token in row['selected_ids']:
        log.select(token)
    require(row['prompt'] == pipe.ids['prompt'] and row['mode'] == 'full' and row['attention'] == 'stock'
            and all(row[k] == v for k, v in log.log().items()) and row['stop_reason'] == 'eot'
            and row['scalar_stop_checks'] == row['decisions'] and row['tokens'] == row['steps'] > 0,
            'wrong mode, feedback, EOT or stop count')
    if ref is not None:
        require(all(row[k] == ref[k] for k in (*log.log(), 'text', 'tokens', 'scalar_stop_checks')),
                'decision or transcript mismatch')
    return dict(decisions=row['decisions'], steps=row['steps'], scalar_stop_checks=row['scalar_stop_checks'],
                stop_reason='eot', sha256=dict(selected_ids=digest(encoded(row['selected_ids'])),
                                               text=digest(row['text'].encode())))


def replay(t, pipe, path, anchor, hooks):
    """Fresh request through Pipeline._run; observe at its pre-filter boundary, never in timed arms."""
    history = {k: [] for k in ('raw_logits', 'layers', 'hidden', 'k', 'v', 'input')}

    class Capture(type(pipe)):
        def __init__(self):
            self.__dict__.update(vars(pipe))

        def prepare(self, *a, **kw):
            self.req = super().prepare(*a, **kw)
            return self.req

        def filter(self, raw, scores, initial):
            req = self.req
            st, ws = req.state, req.workspace
            p = 4 + len(history['raw_logits'])
            require(initial == (p == 4) and st.position == p and st.first_layer == 0 and not req.hooks
                    and st.weights is pipe.weights and raw is req.raw, 'incorrect cursor or direct step')
            if initial:
                hooks()
                require(ws.capture is None and ws.scratch.shape == (st.weights.shape.scratch,)
                        and ws.hidden.shape == (s.W,), 'wrong initial workspace')
                buffers = [ws.scratch, ws.hidden, req.raw, scores, req.token, st.self_kv, st.cross_kv, st.native_cross]
                require(len({x.untyped_storage().data_ptr() for x in buffers}) == len(buffers),
                        'aliased request scratch')
                ws.capture = ws.hidden.new_empty((s.L, s.W))
                for k, x in dict(features=req.features, prompt_kv=st.self_kv[:, :, :4], cross_kv=st.cross_kv,
                                 native_cross=st.native_cross).items():
                    if k not in anchor:
                        require(bool(t.isfinite(x).all()), 'nonfinite prefill: '+k)
                        anchor[k] = x.clone()
                    else:
                        exact(t, x, anchor[k], k)
                st.self_kv[:, :, 4:].fill_(float('nan'))
            else:
                history['input'].append(req.token.clone())
                history['layers'].append(ws.capture.clone())
                history['hidden'].append(ws.hidden.clone())
                history['k'].append(st.self_kv[:, 0, p-1].clone())
                history['v'].append(st.self_kv[:, 1, p-1].clone())
            history['raw_logits'].append(raw.clone())
            for x in (ws.capture, ws.hidden, ws.scratch):
                x.fill_(float('nan'))
            super().filter(raw, scores, initial)

    capture = Capture()
    row = capture.transcribe(path, mode='full')
    hooks()
    st = capture.req.state
    require(row['steps'] > 0 and len(history['raw_logits']) == row['decisions']
            and t.cat(history.pop('input')).tolist() == row['input_ids'], 'bad capture count or feedback')
    arrays = {k: t.stack(v) for k, v in history.items()}
    history.clear()  # the nested class's method closure can outlive this request
    exact(t, arrays['layers'][:, -1], arrays['hidden'], 'final hidden')
    for k, x in arrays.items():
        require(bool(t.isfinite(x).all()), 'nonfinite: '+k)
        exact(t, x, anchor.setdefault(k, x), k)
    exact(t, st.self_kv[:, :, :4], anchor['prompt_kv'], 'prompt changed')
    for i, k in enumerate(('k', 'v')):
        exact(t, st.self_kv[:, i, 4:st.position].transpose(0, 1), anchor[k], 'prefix '+k)
    require(bool(t.isnan(st.self_kv[:, :, st.position:]).all()), 'future slot changed')
    exact(t, st.cross_kv, anchor['cross_kv'], 'cross changed')
    exact(t, st.native_cross, anchor['native_cross'], 'packed cross changed')
    arrays.update(features=capture.req.features, prompt_kv=st.self_kv[:, :, :4],
                  cross_kv=st.cross_kv, native_cross=st.native_cross)
    return row, {k: fingerprint(x) for k, x in arrays.items()}


def pipelines(t, root, synthetic, choice):
    import numpy as np
    from experiments.mel_exact import frontend
    from wmk import models, short_mel
    from wmk.transcriber import _check_pcm
    require(all(synthetic[k] == v for k, v in s.binaries(root, synthetic['arms']).items()),
            'binary changed before import')
    base = root/'base'/s.SO
    require(base.samefile(importlib.util.find_spec('_wmk').origin), 'base is not the normal extension')
    from wmk import inference, runtime
    require(base.samefile(runtime._wmk.__file__) and runtime.LARGE == s.LARGE, 'wrong imported extension')

    class File(inference.Pipeline):
        def _features(self, path, phases):
            with inference.mark('audio', phases=phases):
                samples = self.loader(path)
                _check_pcm(samples, 16000)
                pcm = np.require(samples, requirements=['C', 'A', 'W'])
                mel = self.segment(pcm).to('cuda').to(t.float16)
            with inference.mark('encoder', phases=phases):
                return self.model.encoder(mel[None])

    name = choice['measured']
    trial = s.extension(root/name/s.SO, name)
    stock = File(models.load_openai())  # one verified checkpoint, one stock pack, one stock plan
    plans = {}
    for n, plan in [('base', stock.weights.plan), (name, trial)]:
        attrs = plan.attributes()
        s.check_plan(n, attrs, synthetic['sm_count'])
        image = digest((root/n/s.SO).read_bytes())
        require(encoded(attrs) == encoded(synthetic['attributes'][n]) and image == synthetic['binary_sha256'][n],
                'actual plan differs from screen')
        plans[n] = dict(attributes=attrs, binary_sha256=image)
    require(stock.weights.values8 and not stock.weights.keys4 and type(trial) is not type(stock.weights.plan),
            'plan or packing collision')
    other = copy(stock.weights)
    other.plan = trial  # never swap a plan on the stock engine or modify wmk globals
    engines = {}
    for i, arm in enumerate(arms(choice)):
        engine = copy(stock)
        engine.weights = other if i % 2 else stock.weights
        engine.segment = frontend.segment if i >= 2 else short_mel.segment
        engines[arm] = engine
    return engines, plans


def measure(t, engines, paths, doc):
    names = arms(doc['choice'])
    stock = engines[names[0]]
    modules = tuple(stock.model.modules())

    def hooks():
        require(not any(m._forward_hooks for m in modules), 'leaked model hook')

    def packed():
        return dict(zip(s.INPUTS[:5], map(fingerprint, stock.weights.params), strict=True))

    hooks()
    doc['packed_sha256'] = packed()
    expected = {}
    for clip in DEBUG:
        anchor = {}
        for arm, engine in engines.items():
            row, hashes = replay(t, engine, paths[clip], anchor, hooks)
            result = decisions(engine, row, expected.setdefault(clip, row))
            doc['replay'].append(dict(clip=clip, arm=arm, result=result, tensors=hashes))
        anchor.clear()
    print('replay parity: four arms, two files', flush=True)
    for clip in DEBUG:
        for arm, engine in engines.items():
            row = engine.transcribe(paths[clip], mode='full', audit=True)
            hooks()
            doc['warmup'].append(dict(clip=clip, arm=arm, result=decisions(engine, row, expected[clip])))
    for b, clip, arm in schedule(names):
        engine, path = engines[arm], paths[clip]
        t.cuda.synchronize()
        start = perf_counter_ns()
        row = engine.transcribe(path, mode='full')
        t.cuda.synchronize()
        elapsed = perf_counter_ns()-start
        hooks()
        result = decisions(engine, row, expected[clip])
        doc['visits'].append(dict(block=b, clip=clip, arm=arm, result=result, ns=elapsed))
    require(packed() == doc['packed_sha256'], 'packed parameters changed')
    doc['peak_reserved_bytes'] = t.cuda.max_memory_reserved()


def execute(root, synthetic, doc):
    require(all(os.getenv(k) == v for k, v in ENV.items()) and os.getenv('WMK_DATA'), 'wrong environment')
    import torch as t
    import whisper
    from experiments.mel_exact import probe
    from wmk import contract
    t.set_num_threads(1)
    gpu = t.cuda
    stack = dict(device=gpu.get_device_name(), devices=gpu.device_count(), cc=list(gpu.get_device_capability()),
                 python=list(sys.version_info[:2]), torch=str(t.__version__), cuda=t.version.cuda)
    require(stack == s.STACK and gpu.get_device_properties(0).multi_processor_count == synthetic['sm_count']
            and t.get_num_threads() == 1 and contract.ROOT == ROOT, 'wrong device or checkout')
    require({k: importlib.metadata.version(k) for k in VERSIONS} == VERSIONS, 'dependency drift')
    packages = Path(whisper.__file__).resolve().parent.parent
    for key, h in manifest('source-hashes.json').items():
        if key.startswith('whisper/'):
            require(digest((packages/key).read_bytes()) == h, 'Whisper source drift')
    assets = {file: digest((packages/file).read_bytes()) for file in ASSETS}
    require(assets == ASSETS, 'Whisper asset drift')
    doc['metadata'] = dict(revision_sha256=digest((ROOT/'.revision').read_bytes()), assets_sha256=assets,
                           cpu_capability=t.backends.cpu.get_cpu_capability())
    with t.inference_mode():
        probe.verify(doc)
        check_gate(doc['gate'])
        print('host CPU gate passed: 419 arrays, both paths and dtypes', flush=True)
        paths = {row['id']: path for row, path in contract.clips('debug')}
        require(tuple(paths) == DEBUG, 'only two original debug files permitted')
        engines, doc['plans'] = pipelines(t, root, synthetic, doc['choice'])
        print('loaded stock and trial plans', flush=True)
        measure(t, engines, paths, doc)
        require(all(contract.sha(path) == doc['gate']['debug'][c]['flac_sha256'] for c, path in paths.items()),
                'file changed during measurement')


def run(out, root, original):
    require(root.is_absolute(), 'use absolute --build')
    require(not (original/'incomplete.json').exists(), 'incomplete synthetic run')
    out.mkdir(parents=True, exist_ok=False)
    nested = out/'screen'
    nested.mkdir()
    for k in SCREEN:
        (nested/k).write_bytes((original/k).read_bytes())
    inputs = synthetic, choice, hashes = screen(nested, root)
    print('synthetic selection:', choice['label'], choice['measured'], flush=True)
    doc = dict(protocol=protocol(), choice=choice, screen_sha256=hashes, replay=[], warmup=[], visits=[])
    try:
        execute(root, synthetic, doc)
        files = {'run.json': encoded(doc), 'summary.json': encoded(audit(doc, *inputs))}
        for k, v in files.items():
            (out/k).write_bytes(v)
        (out/'SHA256SUMS').write_bytes(s.sums(files))
        return check(out, root, original)
    except BaseException:
        (out/'incomplete.json').write_bytes(encoded(doc))
        raise


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--screen', type=Path)
    ap.add_argument('--build', type=Path)
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if not a.check and not (a.screen and a.build):
        ap.error('execution requires --screen and --build')
    result = (check if a.check else run)(a.out, a.build, a.screen)
    print(json.dumps(result, sort_keys=True))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        # Avoid printing library errors that can include private paths or input data.
        tb, line = exc.__traceback__, 0
        while tb:
            if tb.tb_frame.f_code.co_filename == __file__:
                line = tb.tb_lineno
            tb = tb.tb_next
        reason = str(exc) if isinstance(exc, Rejected) else type(exc).__name__
        raise SystemExit(f'speech.py:{line}: rejected: {reason}') from None
