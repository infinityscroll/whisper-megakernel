"""CPU-only checks. The fake plan and events exercise the driver, not CUDA math."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import itertools
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch
if __package__:
    from . import synth as s
else:
    import synth as s


class CPU:
    """Map tensor constructors to CPU and check event boundaries without a GPU."""
    def __init__(self):
        self.cuda = self
        self.calls = None

    def __getattr__(self, name):
        obj = getattr(torch, name)
        if name in ('Generator', 'tensor', 'full', 'empty'):
            return lambda *a, **kw: obj(*a, **(kw | {'device': 'cpu'}))
        return obj

    def max_memory_reserved(self):
        return 123456

    def current_stream(self):
        return self

    def synchronize(self):
        assert self.calls is None

    class Event:
        def __init__(self, enable_timing):
            assert enable_timing
            self.initialized = False

        def record(self, stream):
            if self.initialized:
                if stream.calls is None:
                    stream.calls = 0
                else:
                    assert stream.calls == s.REPS
                    stream.calls = None
            self.initialized = True

        def elapsed_time(self, end):
            return 6.0


class FakePlan:
    def __init__(self, cpu, name, broken):
        self.cpu, self.name, self.broken = cpu, name, broken

    def attributes(self):
        attrs = dict(s.ORDERED, sm_count=17, grid=51, active_per_sm=3, kernel_max_threads=512)
        if self.name != 'base':
            attrs['trial_cross_stream'] = self.name
        return attrs

    def step(self, params, own, cross, hidden, scratch, token, logits, capture, p, first, count, layerwise, trace):
        if p < 4:
            raise ValueError('invalid range or position')
        if logits.numel() != s.N:
            raise ValueError('logits')
        assert first == 0 and count == s.L and not trace
        if self.cpu.calls is not None:
            assert capture is None and not layerwise
            self.cpu.calls += 1
        own[:, 0, p].fill_(.25)
        own[:, 1, p].fill_(-.25)
        hidden.fill_(p)
        logits.zero_(); logits[-1] = 1
        if capture is not None:
            capture.fill_(p)
        if self.name == self.broken and layerwise and p == 32:
            logits[1] = -0.  # numerically equal; should disqualify even though finite


class Comparator(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.enterContext(patch.multiple(s, L=2, W=256, H=4, A=16, N=1700))
        self.cpu = CPU()
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.arms = ['base', 'packed', 'pipe6']
        manifest = {}
        for arm in self.arms:
            (self.root/arm).mkdir()
            (self.root/arm/s.SO).write_bytes(arm.encode())
            manifest[arm] = dict(arm=arm, binary_sha256=s.digest(arm.encode()))
        (self.root/'build.json').write_text(json.dumps(dict(arms=manifest)))

    def run_fake(self, smoke=False, broken=None):
        raw = dict(protocol=s.protocol(smoke), arms=self.arms, attributes={}, sm_count=17,
                   validation={n: [] for n in self.arms}, stack=s.STACK, rounds=[],
                   **s.binaries(self.root, self.arms))
        with patch.object(s, 'extension', lambda path, n: FakePlan(self.cpu, n, broken)), redirect_stdout(StringIO()):
            s.execute(self.cpu, self.root, raw)
        return raw

    def test_inputs(self):
        data = s.inputs(self.cpu)
        self.assertEqual(s.fingerprint(data), s.fingerprint(s.inputs(self.cpu)))
        (embed, pos, affine, weights, tied), prior, cross = data
        self.assertEqual(weights.shape, (s.L, 14*s.W**2 + 10*s.W))
        self.assertTrue((affine[::2] == 1).all())
        self.assertTrue(torch.equal(tied.view(-1, 32, 4, 2).transpose(1, 2).flatten(), embed.half().flatten()))
        for t in (embed, pos, affine, weights, tied, prior, cross):
            self.assertTrue(t.is_contiguous() and torch.isfinite(t).all() and t.max() > t.min())

    def test_comparisons(self):
        data, ref = s.inputs(self.cpu), {}
        args = s.arguments(self.cpu, data, 4, 'direct_capture')
        FakePlan(self.cpu, 'base', None).step(*args)
        baseline = s.observe(self.cpu, args, data, ref, 'base', 'direct_capture')['sha256']
        for index, where, label in [(1,(1,0,4,1),'k'), (1,(0,1,4,1),'v'), (1,(1,1,0,0),'prefix_v'),
                                    (1,(1,0,5,0),'future_k'), (2,(1,0,0,0),'cross_k'), (2,(0,1,-1,0),'cross_v'),
                                    (3,0,'hidden'), (7,(0,0),'layers'), (6,-1,'logits')]:
            with self.subTest(field=label):
                changed = args[index].view(torch.int32 if index == 6 else torch.int16)
                changed[where] ^= 1
                row = s.observe(self.cpu, args, data, ref, 'packed', 'direct_capture')
                self.assertIn(label, s.failures(row, 'packed', 4, 'direct_capture', baseline))
                changed[where] ^= 1
        args[6][2] = float('inf')
        self.assertFalse(s.observe(self.cpu, args, data, ref, 'packed', 'direct_capture')['checks']['finite_logits'])

    def test_manifest_identity(self):
        for invalid in [['packed', 'base'], ['base', 'base'], ['base', '../packed']]:
            with self.assertRaises(ValueError):
                s.binaries(self.root, invalid)
        image = self.root/'packed'/s.SO
        image.write_bytes(b'base')
        with self.assertRaises(ValueError):
            s.binaries(self.root, self.arms)
        image.unlink(); image.symlink_to(self.root/'base'/s.SO)
        with self.assertRaises(ValueError):
            s.binaries(self.root, self.arms)

    def test_balance_and_estimator(self):
        for count, r in itertools.product(range(2, 7), range(2)):
            arms = ['base'] + [str(i) for i in range(count-1)]
            order = list(s.schedule(arms, r))
            self.assertEqual(len(order), 12*4*count)
            for p in s.POSITIONS:
                visits = [[n for b, q, n in order if (b, q) == (block, p)] for block in range(12)]
                for a, b in itertools.combinations(arms, 2):
                    self.assertEqual(sum(row.index(a) < row.index(b) for row in visits), 6)
        rows = [dict(block=b, p=p, arm=n, ms=6.0 if n=='base' else 4.5) for b, p, n in s.schedule(self.arms, 0)]
        stats = s.statistics(rows, self.arms, 0)
        self.assertEqual(stats['base']['median_us'], 2000.)
        self.assertEqual(stats['packed']['paired_95_pct'], [25., 25.])

    def test_exclusion_and_baseline(self):
        with self.assertRaisesRegex(ValueError, 'baseline mismatch'):
            self.run_fake(broken='base')
        raw = self.run_fake(broken='packed')
        result = s.audit(raw)
        self.assertEqual(result['eligible'], ['base', 'pipe6'])
        self.assertEqual(result['excluded']['packed']['failed'], ['logits'])
        self.assertEqual([len(r['visits']) for r in raw['rounds']], [96, 96])
        self.assertNotIn('packed', result['rounds'][0])
        raw['validation']['packed'][-1]['exact']['logits'] = True
        with self.assertRaisesRegex(ValueError, 'contradictory'):
            s.audit(raw)

    def test_negative_receipts(self):
        raw = self.run_fake()
        self.assertEqual(len(s.audit(raw)['rounds']), 2)
        for key, value in [('active_per_sm', 2), ('grid', 17), ('grid_factor', 1), ('striped', False),
                           ('clock_probe', True), ('trial_cross_stream', 'pipe6')]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                other = deepcopy(raw)
                other['attributes']['packed'][key] = value
                s.audit(other)
        for damage in (lambda r: r['rounds'].pop(), lambda r: r['rounds'][1]['visits'].pop(),
                       lambda r: r['rounds'][0]['visits'].reverse(),
                       lambda r: r['rounds'][0]['visits'][0].update(ms=0.),
                       lambda r: r['rounds'][0]['post'][0]['checks'].update(cross_v=False),
                       lambda r: r['validation']['base'].pop(2),
                       lambda r: r['validation']['base'][0]['checks'].update(finite_k=False),
                       lambda r: r['binary_sha256'].update(base='f'*64),
                       lambda r: r['attributes']['base'].update(trial_cross_stream='base')):
            other = deepcopy(raw)
            damage(other)
            with self.assertRaises(ValueError):
                s.audit(other)

    def test_offline_reader(self):
        raw = self.run_fake(smoke=True)
        self.assertEqual(s.audit(raw)['rounds'], [])
        s.save(self.root, raw)
        out = subprocess.check_output([sys.executable, '-BS', s.__file__, '--check', '--out', str(self.root)])
        self.assertEqual(json.loads(out), s.read(self.root, self.root))
        path = self.root/'summary.json'
        path.write_bytes(b'{}')
        with self.assertRaisesRegex(ValueError, 'checksum'):
            s.read(self.root)
        files = {k: (self.root/k).read_bytes() for k in ['run.json', 'summary.json']}
        (self.root/'SHA256SUMS').write_bytes(s.sums(files))
        with self.assertRaisesRegex(ValueError, 'stale summary'):
            s.read(self.root)


if __name__ == '__main__':
    unittest.main()
