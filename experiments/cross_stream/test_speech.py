"""CPU-only fixtures: exercise the real Pipeline loop, never load ASR weights or call CUDA."""
from collections import Counter
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from itertools import permutations
import json
import subprocess
import sys
from types import ModuleType, SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
import torch

if __package__:
    from . import speech as p, test_synth
else:
    import speech as p
    import test_synth


class Protocol(unittest.TestCase):
    def test_balanced_disjoint(self):
        names = p.arms(dict(label='selected'))
        order = list(p.schedule(names))
        self.assertEqual(len(set(order)), 96)
        for clip in p.DEBUG:
            self.assertEqual(sum(c == clip for _, c, _ in order[::8]), 6)
            for start in range(0, 12, 4):
                visits = [[n for b, c, n in order if (b, c) == (block, clip)] for block in range(start, start+4)]
                for slot in zip(*visits, strict=True):
                    self.assertCountEqual(slot, names)
                self.assertCountEqual([pair for v in visits for pair in zip(v, v[1:])], permutations(names, 2))
                for a, b in permutations(names, 2):
                    self.assertEqual(sum(v.index(a) < v.index(b) for v in visits), 2)
        times = {(b, c, n): [10, 9, 8, 7][names.index(n)]*10**6 for b, c, n in order}
        report = p.statistics(times, names)
        self.assertEqual(len(report['contrasts']), 5)
        self.assertEqual(report['two_file_block_mean_ms'][names[1]], [9.]*12)
        for v in report['contrasts']['selected_candidate_vs_base_short']['paired_95_pct']:
            self.assertAlmostEqual(v, 30.)

    def test_synthetic_only_selection(self):
        arms = ['base', 'pipe6', 'packed', 'async4']
        def choice(floors, regress, lower=1.):
            summary = dict(smoke=False, eligible=arms, rounds=[])
            raw = dict(rounds=[])
            for r in range(2):
                summary['rounds'].append({n: dict(median_reduction_pct=f[r], paired_95_pct=[lower, 4.])
                                          for n, f in zip(arms[1:], floors, strict=True)})
                # A block-scale nuisance term must cancel inside the ratio.
                visits = [dict(block=b, p=pos, arm=n, ms=(100 if n=='base' else
                              regress.get(n, 97) if r == 1 and pos == 447 else 98)*(b+1.))
                          for b, pos, n in p.s.schedule(arms, r)]
                raw['rounds'].append(dict(visits=visits))
            return p.select(raw, summary)
        floors = [(3., 5.), (6., 2.), (4., 1.)]
        self.assertEqual(choice(floors, {})['measured'], 'pipe6')
        self.assertEqual(choice([(3., 5.)]*3, {})['measured'], 'async4')
        self.assertEqual(choice(floors, dict(pipe6=101.))['measured'], 'pipe6')
        self.assertEqual(choice(floors, dict(pipe6=101.001))['measured'], 'packed')
        trial = choice(floors, dict.fromkeys(arms[1:], 102.))
        self.assertEqual((trial['measured'], trial['label']), ('pipe6', 'rejected_diagnostic'))
        self.assertFalse(trial['trials']['pipe6']['repeatable_screen'])
        self.assertEqual(choice(floors, {}, lower=0.)['label'], 'rejected_diagnostic')
        self.assertEqual(choice([(.99, 2.)]*3, {})['label'], 'rejected_diagnostic')
        self.assertEqual(choice([(1., 2.)]*3, {})['label'], 'selected')
        with self.assertRaises(ValueError):
            p.select({}, dict(smoke=True, rounds=[]))
        with self.assertRaises(ValueError):
            p.select({}, dict(smoke=False, eligible=['base'], rounds=[{}, {}]))


class CPU:
    """Only the timing fences and allocator query are stubbed; all tensors live on CPU."""
    def __init__(self):
        self.syncs = 0
        self.cuda = self

    def __getattr__(self, name):
        return getattr(torch, name)

    def synchronize(self):
        self.syncs += 1

    def max_memory_reserved(self):
        return 1234


class Fixture(unittest.TestCase):
    def setUp(self):
        # Tiny synthetic receipt with the actual synthetic driver and validator.
        fixture = test_synth.Comparator()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        root = self.root = fixture.root
        self.out, self.full = root/'speech', root/'full'
        self.full.mkdir()
        build = json.loads((root/'build.json').read_text())
        build.update(base=p.build.ORIGINAL, ordered=p.build.ORDERED)
        for a in build['arms'].values():
            a.update(source=p.build.ORIGINAL, spill_free=True)
        (root/'build.json').write_bytes(p.encoded(build))
        raw = fixture.run_fake()
        for batch in raw['rounds']:
            for v in batch['visits']:
                if v['arm'] == 'packed':
                    v['ms'] *= .96
        p.s.save(self.full, raw)
        self.inputs = p.screen(self.full, root)
        self.assertEqual(self.inputs[1]['measured'], 'packed')
        self.assertEqual(self.inputs[1]['label'], 'selected')
        self.cpu = CPU()
        self.enterContext(patch.multiple(p.s, L=2, W=8))
        # Stub just the module identity and plans before importing wmk.inference.
        import wmk
        self.enterContext(patch.dict(vars(wmk)))
        module = ModuleType('_wmk')
        module.__file__ = str(root/'base'/p.s.SO)
        module.__spec__ = p.importlib.util.spec_from_file_location('_wmk', module.__file__)
        self.enterContext(patch.dict(sys.modules, _wmk=module))
        from wmk import inference, models, runtime, short_mel
        from experiments.mel_exact import frontend
        outer = self
        self.error = None
        self.log = Counter()

        class Plan:
            name = 'base'

            def attributes(self):
                return raw['attributes'][self.name]

            def step(self, params, own, cross, hidden, scratch, token, logits, capture, pos, first, count,
                     layerwise, trace):
                outer.assertEqual((first, count, layerwise, trace), (0, 2, False, False))
                outer.log['step', self.name, capture is not None] += 1
                hidden.fill_(pos)
                own[:, 0, pos].fill_(pos)
                own[:, 1, pos].fill_(-pos)
                if capture is not None:
                    capture.fill_(pos)
                logits.zero_()
                logits[4 if pos == 4 else 7] = 1.
                if self.name != 'base' and pos == 4:
                    if outer.error == 'logits':
                        logits[-1] = -0.
                    elif outer.error == 'hidden':
                        hidden[0] = 0.
                    elif outer.error == 'kv':
                        own[0, 1, pos, 0] += 1
                    elif outer.error == 'prefix':
                        own[0, 0, 0, 0] += 1
                    elif outer.error == 'future':
                        own[0, 0, -1, 0] = 0.
                    elif outer.error == 'cross':
                        cross.fill_(42.)
                    elif outer.error == 'nonfinite':
                        logits[-1] = float('inf')

        class Trial(Plan):
            name = 'packed'

        class State(runtime.State):
            def __post_init__(self):
                self.native_cross = self.cross_kv.clone()

        class Transfer:
            def __init__(self, x):
                self.x = x

            def to(self, target):
                outer.assertEqual(target, 'cuda')
                return torch.tensor(self.x)

        def segment(a):
            def impl(x):
                self.log['frontend', a] += 1
                return Transfer(x)
            return impl

        def loader(path):
            self.log['loader'] += 1
            return np.array([p.DEBUG.index(path)+1], dtype=np.float32)

        def initialize(pipe, model):
            pipe.model = model
            pipe.loader = loader
            pipe.ids = {'prompt': [1, 2, 3, 4], 'eot': 7}
            pipe.masks = (torch.tensor([14]), torch.tensor([7]))
            pipe.tokenizer = NS(decode=lambda tokens: 'PRIVATE TEST RESULT')
            params = tuple(torch.ones(2) for _ in range(5))
            pipe.weights = NS(plan=Plan(), values8=True, keys4=False, params=params,
                              shape=runtime.Shape(2, 8, 1, 10, 3, 16))

        def prepare(pipe, path, trace=False, phases=None):
            features = pipe._features(path, phases)
            model._forward_hooks['stub'] = True
            def close():
                if self.error != 'hook':
                    model._forward_hooks.clear()
            state = State(pipe.weights, torch.zeros(2, 2, 10, 8).half(), torch.zeros(2, 2, 3, 8).half())
            scratch = torch.empty(pipe.weights.shape.scratch, dtype=torch.half)
            hidden = scratch[:8] if self.error == 'alias' else torch.empty(8, dtype=torch.half)
            ws = runtime.Workspace(hidden, scratch, None)
            raw = torch.zeros(16)
            raw[3] = 1
            return inference.Prepared(features, {}, [NS(remove=close)], state, ws, raw,
                                      torch.empty_like(raw), torch.empty(1, dtype=torch.long))

        model = NS(_forward_hooks={}, modules=lambda: [model], encoder=lambda mel: mel)
        self.load = self.enterContext(patch.object(models, 'load_openai', return_value=model))
        self.enterContext(patch.object(short_mel, 'segment', segment('short')))
        self.enterContext(patch.object(frontend, 'segment', segment('candidate')))
        self.enterContext(patch.object(p.s, 'extension', return_value=Trial()))
        self.enterContext(patch.object(inference.Pipeline, '__init__', initialize))
        self.enterContext(patch.object(inference.Pipeline, 'prepare', prepare))
        self.enterContext(patch.object(inference.Pipeline, 'check_decision',
                                      lambda _, x, history: (int(x.argmax()), 1.)))

    def execute(self, root, synthetic, doc):
        self.engines, doc['plans'] = p.pipelines(self.cpu, root, synthetic, doc['choice'])
        doc['metadata'] = dict(revision_sha256='a'*64, assets_sha256=p.ASSETS, cpu_capability='AVX512')
        clips = [r for r in p.manifest('audio.json')['clips'] if r['split'] == 'debug']
        debug = {r['id']: dict(samples=r['samples'], flac_sha256=r['sha256'], pcm_sha256=h)
                 for r, h in zip(clips, p.PCM)}
        counts = {**dict.fromkeys(p.DEBUG, 1), 'silence': 8, 'last-impulse': 8, 'both-ends': 8, 'noise': 320,
                  'late-peak': 64, 'gain': 5, 'signed-zero': 1, 'strided': 1, 'reversed': 1, 'readonly': 1}
        doc['gate'] = dict(matched=419, counts=counts, seed=20261227, debug=debug, pcm_fp32_fp16_sha256='a'*64)
        p.measure(self.cpu, self.engines, {c: c for c in p.DEBUG}, doc)

    def run_fixture(self):
        with patch.object(p, 'execute', self.execute), redirect_stdout(StringIO()):
            return p.run(self.out, self.root, self.full)

    def test_full_loop_and_offline_check(self):
        summary = self.run_fixture()
        self.load.assert_called_once_with()
        self.assertEqual(summary['files'], 96)
        self.assertEqual(self.log['loader'], 112)
        self.assertEqual(self.cpu.syncs, 192)
        stock, selected, base_cpu, selected_cpu = self.engines.values()
        self.assertIs(stock.weights, base_cpu.weights)
        self.assertIs(selected.weights, selected_cpu.weights)
        self.assertIs(stock.weights.params, selected.weights.params)
        self.assertIsNot(stock.weights.plan, selected.weights.plan)
        self.assertIsNot(stock.segment, base_cpu.segment)
        self.assertIs(stock.segment, selected.segment)
        for plan in ['base', 'packed']:
            self.assertEqual(self.log['step', plan, True], 8)
            self.assertEqual(self.log['step', plan, False], 104)
        for front in ['short', 'candidate']:
            self.assertEqual(self.log['frontend', front], 56)
        for path in self.out.rglob('*'):
            if path.is_file():
                text = path.read_text()
                for disallowed in ['PRIVATE TEST RESULT', '"selected_ids": [', str(self.root), '"input_ids"']:
                    self.assertNotIn(disallowed, text)
        cli = [sys.executable, '-BIS', p.__file__, '--check', '--out', self.out]
        self.assertEqual(json.loads(subprocess.check_output(cli)), json.loads(p.encoded(summary)))
        with self.assertRaises(FileExistsError):
            self.run_fixture()
        (self.full/'summary.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'supplied synthetic'):
            p.check(self.out, original=self.full)
        (self.root/'packed'/p.s.SO).write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            p.check(self.out, self.root)
        # A different *valid* synthetic receipt, even with the same summary, must not substitute.
        other = deepcopy(self.inputs[0])
        other['inputs']['weights'] = 'f'*64
        p.s.save(self.out/'screen', other)
        with self.assertRaisesRegex(ValueError, 'screen drift'):
            p.check(self.out)
        (self.out/'screen'/'run.json').write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            p.check(self.out)

    def test_binary_drift_stops_before_model_or_trial_import(self):
        raw, choice, _ = self.inputs
        (self.root/'packed'/p.s.SO).write_bytes(b'not screened')
        with self.assertRaisesRegex(ValueError, 'manifest mismatch'):
            p.pipelines(self.cpu, self.root, raw, choice)
        p.s.extension.assert_not_called()
        self.load.assert_not_called()

    def test_replay_rejects_corruption_before_timing(self):
        raw, choice, _ = self.inputs
        engines, _ = p.pipelines(self.cpu, self.root, raw, choice)
        for error in ('logits', 'hidden', 'kv', 'prefix', 'future', 'cross', 'nonfinite', 'alias', 'hook'):
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.error = error
                p.measure(self.cpu, engines, {c: c for c in p.DEBUG}, dict(choice=choice, replay=[]))
        self.assertEqual(self.cpu.syncs, 0)

    def test_receipt_failure_modes(self):
        self.run_fixture()
        doc = json.loads((self.out/'run.json').read_bytes())
        for change in [lambda d: d['gate'].update(matched=418),
                       lambda d: d['gate']['debug'][p.DEBUG[0]].update(samples=42),
                       lambda d: d['plans']['packed'].update(binary_sha256='f'*64),
                       lambda d: d['choice'].update(measured='pipe6'),
                       lambda d: d['screen_sha256'].update({'run.json': 'f'*64}),
                       lambda d: d['replay'][1]['tensors'].update(raw_logits='f'*64),
                       lambda d: d['replay'][1]['result'].update(text='leak'),
                       lambda d: d['warmup'].pop(), lambda d: d['visits'].reverse(),
                       lambda d: d['visits'][0].update(ns=0),
                       lambda d: d['visits'][0]['result'].update(stop_reason='length'),
                       lambda d: d['visits'][0]['result'].update(scalar_stop_checks=2),
                       lambda d: d['visits'][0]['result']['sha256'].update(selected_ids='f'*64)]:
            with self.subTest(line=change.__code__.co_firstlineno), self.assertRaises(ValueError):
                other = deepcopy(doc)
                change(other)
                p.audit(other, *self.inputs)
        doc['visits'][0]['ns'] += 123456789
        (self.out/'run.json').write_bytes(p.encoded(doc))
        with self.assertRaisesRegex(ValueError, 'checksum'):
            p.check(self.out)
        files = {k: (self.out/k).read_bytes() for k in p.SCREEN[:2]}
        (self.out/'SHA256SUMS').write_bytes(p.s.sums(files))
        with self.assertRaisesRegex(ValueError, 'stale speech'):
            p.check(self.out)


if __name__ == '__main__':
    unittest.main()
