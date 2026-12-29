"""Pure CPU tests: fabricated activity records and a synthetic-screen fixture, never CUDA."""
from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch

if __package__:
    from . import trace as tr
else:
    import trace as tr

s = tr.s
ATTRS = dict(s.ORDERED, sm_count=17, grid=51, active_per_sm=3, kernel_max_threads=512)


def events(layers=1, extra=False):
    calls, api, gpu = [], [], []
    for i in range(layers+extra):
        direct = i < layers
        start = 100*i + 1
        corr = 42 + i
        if direct:
            calls.append(tr.Event(kind=tr.RANGE, correlation=corr, first=i, span=32//layers))
        api.append(tr.Event(kind=tr.COOP if direct else tr.REGULAR, correlation=corr,
                            thread=7, start=start, end=start+10))
        gpu.append(tr.Event(kind=tr.KERNEL, correlation=corr, start=start+500, end=start+570,
                            context=2, stream=3, decoder=direct, launch_type=direct,
                            grid=51, block=256, simple=1))
    return calls + api[::-1] + gpu[::-1]  # intentionally unordered activity buffers


class ActivityTest(unittest.TestCase):
    def test_pass(self):
        for mode, n in [('direct', 1), ('layerwise', 32)]:
            self.assertEqual(tr.check(events(n), 0, 3, ATTRS, mode),
                             dict(cooperative_calls=n, kernels=n, regular_calls=0))
        rows = events(extra=True)
        with self.assertRaisesRegex(ValueError, 'count'):
            tr.check(rows, 0, 3, ATTRS, 'direct')
        self.assertEqual(tr.validate(rows, 0, 3, ATTRS, 'direct', True),
                         dict(cooperative_calls=1, regular_calls=1, kernels=2, extra_kernel_rejected=True))
        for broken in (events(), rows[:-1], rows+[tr.Event(kind=5)]):
            with self.assertRaises(ValueError):
                tr.validate(broken, 0, 3, ATTRS, 'direct', True)
        rows[-2].correlation = 123
        with self.assertRaisesRegex(ValueError, 'orphan'):
            tr.validate(rows, 0, 3, ATTRS, 'direct', True)

    def test_missing_or_extra(self):
        for rows in ([], events()[:-1], events()[1:], events(32), events()+events(),
                     *[events()+[tr.Event(kind=k)] for k in (5, 6, 7, 8, 77)]):
            with self.assertRaises(ValueError):
                tr.check(rows, 0, 3, ATTRS, 'direct')
        with self.assertRaisesRegex(ValueError, 'dropped'):
            tr.check(events(), 1, 3, ATTRS, 'direct')
        with self.assertRaisesRegex(ValueError, 'stream'):
            tr.check(events(), 0, 99, ATTRS, 'direct')

    def test_disconnected(self):
        for kind, invalid in [
            (tr.RANGE, dict(first=1, span=32, correlation=99)),
            (tr.COOP, dict(kind=tr.REGULAR, thread=99, start=0, end=103, correlation=0)),
            (tr.KERNEL, dict(correlation=43, end=602, device=1, context=3, stream=4, graph=5,
                             node=6, device_launch=1, launch_type=0, decoder=0, grid=17, block=128, simple=0)),
        ]:
            for key, value in invalid.items():
                rows = events(32)
                event, = [e for e in rows if e.kind == kind and e.correlation == 42]
                setattr(event, key, value)
                with self.subTest(kind=kind, key=key), self.assertRaises(ValueError):
                    tr.check(rows, 0, 3, ATTRS, 'layerwise')
        rows = events(32)
        for e in rows:
            if e.correlation == 43:
                e.correlation = 42  # all three sources agree, but correlation is not unique
        with self.assertRaisesRegex(ValueError, 'ambiguous'):
            tr.check(rows, 0, 3, ATTRS, 'layerwise')


def make_screen(build, screen, smoke=False):
    arms = ['base', 'packed', 'pipe4', 'pipe6']
    eligible = arms[:-1]
    attrs, manifest = {}, {}
    for n in arms:
        (build/n).mkdir(parents=True, exist_ok=True)
        (build/n/s.SO).write_bytes(n.encode())
        manifest[n] = dict(arm=n, binary_sha256=s.digest(n.encode()), spill_free=True,
                           source=tr.producer.ORIGINAL)
        attrs[n] = dict(ATTRS) if n == 'base' else dict(ATTRS, trial_cross_stream=n)
    attrs['pipe6'] = s.NO_GRID
    (build/'build.json').write_bytes(s.encoded(dict(arms=manifest, base=tr.producer.ORIGINAL,
                                                   ordered=tr.producer.ORDERED)))
    cfg = s.protocol(smoke)

    def row(n, p, mode):
        capture = mode.endswith('_capture')
        fields = ['k', 'v', 'hidden', 'logits'] + (['layers'] if capture else [])
        guards = s.GUARDS | {'finite_'+k for k in fields} | ({'last_layer'} if capture else set())
        return dict(arm=n, p=p, mode=mode, checks=dict.fromkeys(guards, True),
                    sha256=dict.fromkeys(fields, 'a'*64), exact=dict.fromkeys(fields, True))

    validation = {n: [row(n, p, m) for p in cfg['positions'] for m in s.MODES] for n in eligible}
    validation['pipe6'] = []
    rounds = [dict(round=r, visits=[dict(block=b, p=p, arm=n, ms=1.) for b, p, n in s.schedule(eligible, r)],
                   post=[row(n, p, 'post') for n in eligible for p in s.POSITIONS]) for r in range(cfg['rounds'])]
    raw = dict(protocol=cfg, arms=arms, stack=s.STACK, sm_count=17, attributes=attrs,
               inputs=dict.fromkeys(s.INPUTS, 'b'*64), negative_controls=['position_3', 'short_logits'],
               validation=validation, rounds=rounds, peak_reserved_bytes=1, **s.binaries(build, arms))
    screen.mkdir(exist_ok=True)
    s.save(screen, raw)


class IdentityTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.object(s, 'DRAWS', 64))  # keep fixture recomputation short
        root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.build, self.screen = root/'build', root/'full'
        make_screen(self.build, self.screen)

    def test_selection(self):
        names, raw, proof = tr.load(self.build, self.screen, None)
        self.assertEqual(names, ['base', 'packed', 'pipe4'])
        self.assertEqual(list(proof['binary_sha256']), names)
        self.assertEqual(tr.load(self.build, self.screen, 'pipe4')[0], ['base', 'pipe4'])
        for arm in ('base', 'pipe6', 'not-built', '../pipe4'):
            with self.assertRaisesRegex(ValueError, 'eligible'):
                tr.load(self.build, self.screen, arm)
        attrs = dict(ATTRS, trial_cross_stream='pipe4')
        plan = SimpleNamespace(attributes=lambda: attrs)
        tr.verify_plan(plan, raw, 'pipe4')
        for key, value in [('active_per_sm', 4), ('grid', 17), ('trial_cross_stream', 'packed')]:
            with patch.dict(attrs, {key: value}), self.assertRaises(ValueError):
                tr.verify_plan(plan, raw, 'pipe4')
        make_screen(self.build, self.screen, smoke=True)
        with self.assertRaisesRegex(ValueError, 'full screen'):
            tr.load(self.build, self.screen, None)

    def test_changed_or_aliased_input(self):
        link = self.build.parent/'alias'
        link.symlink_to(self.screen)
        for path in (link, Path('.')):
            with self.assertRaises(ValueError):
                tr.load(self.build, path, None)
        for path in (self.build/'build.json', self.build/'packed'/s.SO, self.screen/'run.json',
                     self.screen/'summary.json', self.screen/'SHA256SUMS'):
            original = path.read_bytes()
            path.write_bytes(original+b' ')
            with self.subTest(path=path), self.assertRaises(ValueError):
                tr.load(self.build, self.screen, 'pipe4')
            path.write_bytes(original)
            alias = path.with_suffix('.bak')
            path.rename(alias)
            path.symlink_to(alias)
            with self.subTest(path=path), self.assertRaises(ValueError):
                tr.load(self.build, self.screen, 'pipe4')
            path.unlink()
            alias.rename(path)


if __name__ == '__main__':
    unittest.main()
