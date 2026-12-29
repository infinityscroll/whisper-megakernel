"""CPU-only tests of the opt-in CLI. No native imports, audio, CUDA, checkpoint or timings."""
from contextlib import nullcontext, redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

from experiments.cross_stream import try_file as app
from wmk import contract

study = app.study
TOKENS = study.manifest('tokens.json')


def log(text, *, count=3, eot=True):
    decisions = contract.Decisions(TOKENS['eot'])
    for _ in range(count-int(eot)):
        decisions.select(42)
    if eot:
        decisions.select(TOKENS['eot'])
    return dict(**decisions.log(), text=text, tokens=count-int(eot), mode='full', attention='stock',
                prompt=TOKENS['prompt'], scalar_stop_checks=count)


class Example(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.dirs = tuple(root/n for n in ('build', 'full', 'speech'))
        for folder in self.dirs:
            folder.mkdir()
        self.build, self.screen, self.speech = self.dirs
        self.paths = {clip: root/clip for clip in study.DEBUG}
        self.synthetic = dict(arms=list(study.build.ARMS), sm_count=17,
                              manifest_json=(study.HERE/'codegen.json').read_text())
        self.doc = dict(choice=dict(label='selected', measured='pipe6'), plans={'base': {}, 'pipe6': {}},
                        packed_sha256=dict(zip(study.s.INPUTS[:5], range(5))), replay=[])

    def test_receipt_policy(self):
        raw = study.encoded(self.synthetic)
        (self.screen/'run.json').write_bytes(raw)
        (self.speech/'run.json').write_bytes(study.encoded(self.doc))
        contrasts = {a+'_vs_base_short': dict(clears_descriptive_floor=True) for a in ('selected_short', app.ARM)}
        summary = dict(contrasts=contrasts, selection=self.doc['choice'], screen_sha256={'run.json': study.digest(raw)})
        with patch.object(study, 'check', return_value=summary) as check:
            self.assertEqual(app.receipts(*self.dirs), (self.synthetic, self.doc))
            check.assert_called_once_with(self.speech, self.build, self.screen)
            for field, changes in [(summary['selection'], dict(label='rejected_diagnostic')),
                                   (summary['screen_sha256'], {'run.json': 'f'*64}),
                                   *((v, dict(clears_descriptive_floor=False)) for v in contrasts.values())]:
                with patch.dict(field, changes), self.assertRaises(study.Rejected):
                    app.receipts(*self.dirs)
            with self.assertRaises(study.Rejected):
                app.receipts(study.ROOT, self.screen, self.speech)

    def test_isolated_cli_and_no_unverified_module(self):
        cmd = [sys.executable, '-BIS', app.__file__, '--build', self.build, '--screen', self.screen,
               '--speech', self.speech, self.build/'caller.flac']
        (self.build/'caller.flac').touch()
        result = subprocess.run(cmd, text=True, capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, '')
        self.assertNotIn(str(self.build.parent), result.stderr)
        with patch.object(study.s, 'binaries', return_value={'arms': ['wrong']}), \
                patch.object(app.importlib.util, 'module_from_spec') as load, self.assertRaises(study.Rejected):
            app.load_base(self.build, self.synthetic)
        load.assert_not_called()

    def test_loads_only_exact_screened_base(self):
        module, loader = object(), Mock()
        path = sys.path.copy()
        with patch.dict(sys.modules), patch.object(study.s, 'binaries', return_value=self.synthetic), \
                patch.object(app.importlib.util, 'spec_from_file_location', return_value=NS(loader=loader)) as spec, \
                patch.object(app.importlib.util, 'module_from_spec', return_value=module):
            sys.modules.pop('_wmk', None)
            app.load_base(self.build, self.synthetic)
            spec.assert_called_once_with('_wmk', self.build/'base'/study.s.SO)
            loader.exec_module.assert_called_once_with(module)
            self.assertIs(sys.modules['_wmk'], module)
            self.assertEqual(sys.path, path)
            with self.assertRaises(study.Rejected):
                app.load_base(self.build, self.synthetic)

    def test_host_requires_fresh_gate(self):
        stack = study.s.STACK
        t = NS(__version__=stack['torch'], version=NS(cuda=stack['cuda']), set_num_threads=Mock(), inference_mode=nullcontext,
               get_num_threads=lambda: 1, backends=NS(cpu=NS(get_cpu_capability=lambda: 'AVX512')),
               cuda=NS(get_device_name=lambda: stack['device'], device_count=lambda: 1,
                       get_device_capability=lambda: stack['cc'], get_device_properties=lambda _: NS(multi_processor_count=17)))
        gate = {'fake': 419}
        self.doc.update(metadata=dict(cpu_capability='AVX512', revision_sha256='revision'), gate=gate)
        probe = NS(verify=Mock(side_effect=lambda doc: doc.update(gate=gate)))
        sources = study.manifest('source-hashes.json') | study.ASSETS
        def sha(path):
            return 'revision' if path.name == '.revision' else sources[path.relative_to(self.build).as_posix()]
        with patch.dict(os.environ, **study.ENV, WMK_DATA=str(contract.DATA)), patch.object(contract, 'sha', sha), \
                patch.dict(sys.modules, {'experiments.mel_exact': NS(probe=probe),
                                         'whisper': NS(__file__=self.build/'whisper/__init__.py')}), \
                patch.object(study, 'check_gate') as checked, \
                patch.object(contract, 'clips', return_value=[({'id': k}, v) for k, v in self.paths.items()]), \
                patch.object(app.importlib.metadata, 'version', study.VERSIONS.__getitem__):
            self.assertEqual(app.host(t, self.synthetic, self.doc), self.paths)
            probe.verify.assert_called_once()
            checked.assert_called_once_with(gate)
            self.doc['gate'] = {'different': True}
            with self.assertRaisesRegex(study.Rejected, 'different host mel'):
                app.host(t, self.synthetic, self.doc)
            self.doc['metadata']['cpu_capability'] = 'AVX2'
            with self.assertRaisesRegex(study.Rejected, 'CPU capability'):
                app.host(t, self.synthetic, self.doc)

    def mock_engines(self):
        weights = NS(params=tuple(range(5)))
        model = NS(modules=lambda: [NS(_forward_hooks={})])
        engines = {a: NS(model=model, weights=weights, ids=TOKENS, transcribe=Mock()) for a in ('base_short', app.ARM)}
        debug = log('PRIVATE DEBUG FIXTURE')
        hashes = dict(raw_logits='expected')
        for clip in study.DEBUG:
            for arm, pipe in engines.items():
                self.doc['replay'].append(dict(clip=clip, arm=arm, result=study.decisions(pipe, debug), tensors=hashes))
        self.enterContext(patch.object(app, 'load_base'))
        self.pipelines = self.enterContext(patch.object(study, 'pipelines', return_value=(engines, self.doc['plans'])))
        self.enterContext(patch.object(study, 'fingerprint', lambda x: x))
        self.replay = self.enterContext(patch.object(study, 'replay', return_value=(debug, hashes)))
        engines[app.ARM].transcribe.return_value = debug
        return engines

    def test_serial_one_load_and_length_stop(self):
        self.assertFalse(app.output(log('at cap', count=224))['truncated'])
        with self.assertRaises(ValueError):
            app.output(log('bad feedback') | dict(scalar_stop_checks=0))
        engines = self.mock_engines()
        first, second = self.build/'one.wav', self.build/'two.flac'
        first.touch(); second.touch()
        responses = iter([log('first'), log('second', count=224, eot=False)])
        def transcribe(path, *, mode, audit=False):
            self.assertEqual(mode, 'full')
            if audit:
                self.assertIn(path, self.paths.values())
                return log('PRIVATE DEBUG FIXTURE')
            return next(responses)
        engines[app.ARM].transcribe.side_effect = transcribe
        argv = ['try_file', '--build', str(self.build), '--screen', str(self.screen), '--speech', str(self.speech),
                str(first), str(second)]
        with patch.object(sys, 'argv', argv), patch.dict(sys.modules, torch=NS(inference_mode=nullcontext)), \
                patch.object(app, 'receipts', return_value=(self.synthetic, self.doc)), \
                patch.object(app, 'host', return_value=self.paths), redirect_stdout(StringIO()) as buffer:
            app.main()
        self.pipelines.assert_called_once()
        engines['base_short'].transcribe.assert_not_called()
        self.assertEqual(self.replay.call_count, 4)
        self.assertEqual([json.loads(line) for line in buffer.getvalue().splitlines()], [
            dict(text='first', decisions=3, stop_reason='eot', truncated=False),
            dict(text='second', decisions=224, stop_reason='length', truncated=True)])

    def test_abort_before_user_inference(self):
        engines = self.mock_engines()
        for target, key, value, why in [(self.doc, 'plans', {}, 'plan drift'),
                                        (self.doc, 'packed_sha256', {}, 'packed weights drift'),
                                        (self.doc['replay'][0], 'tensors', {}, 'replay drift')]:
            with patch.dict(target, {key: value}), self.assertRaisesRegex(study.Rejected, why):
                app.ready(None, self.build, self.synthetic, self.doc, self.paths)
        for engine in engines.values():
            engine.transcribe.assert_not_called()


if __name__ == '__main__':
    unittest.main()
