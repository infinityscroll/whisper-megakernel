"""Development only: try the jointly screened decoder and CPU mel on trusted local files."""
import argparse
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import sys

if __name__ == '__main__':
    if not sys.flags.isolated:
        raise SystemExit('Run with python -IB in a trusted environment; see try_file.md.')
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root/'python'), str(root)]  # never put a build or receipt directory here

from experiments.cross_stream import speech as study
from experiments.cross_stream.speech import require


ARM = 'selected_candidate'


def receipts(build, screen, speech):
    for path in (build, screen, speech):
        require(path.is_absolute() and path.is_dir() and not path.resolve().is_relative_to(study.ROOT),
                'use absolute build and receipt directories outside the checkout')
    require(screen.resolve() != (speech/'screen').resolve(), 'supply the original full screen, not its copy')
    raw = (speech/'run.json').read_bytes()
    summary = study.check(speech, build, screen)  # includes full synthetic re-audit and binary hashes
    original = (screen/'run.json').read_bytes()
    require(raw == (speech/'run.json').read_bytes() and
            study.digest(original) == summary['screen_sha256']['run.json'], 'receipts changed')
    require(summary['selection']['label'] == 'selected' and all(
        summary['contrasts'][arm+'_vs_base_short']['clears_descriptive_floor']
        for arm in ('selected_short', ARM)), 'no qualifying decoder and joint two-file result')
    synthetic = json.loads(original)
    manifest = json.loads(synthetic['manifest_json'])
    frozen = json.loads((study.HERE/'codegen.json').read_bytes())
    require(synthetic['arms'] == list(study.build.ARMS) and manifest['nvcc'] == frozen['nvcc'] and
            all(manifest['arms'][n]['source'] == frozen['arms'][n]['source'] for n in synthetic['arms']),
            'expected the frozen six-arm source and compiler')
    return synthetic, json.loads(raw)


def host(t, synthetic, doc):
    from experiments.mel_exact import probe
    from wmk import contract
    import whisper
    data = Path(os.getenv('WMK_DATA', ''))
    require(contract.ROOT == study.ROOT and data.is_absolute() and contract.DATA == data.resolve() and
            all(os.getenv(k) == v for k, v in study.ENV.items()), 'wrong checkout or environment')
    t.set_num_threads(1)
    gpu = t.cuda
    stack = dict(device=gpu.get_device_name(), devices=gpu.device_count(), cc=list(gpu.get_device_capability()),
                 python=list(sys.version_info[:2]), torch=str(t.__version__), cuda=t.version.cuda)
    require(stack == study.s.STACK and gpu.get_device_properties(0).multi_processor_count == synthetic['sm_count']
            and t.get_num_threads() == 1 and t.backends.cpu.get_cpu_capability() == doc['metadata']['cpu_capability'],
            'wrong GPU, CPU capability or runtime')
    require(contract.sha(study.ROOT/'.revision') == doc['metadata']['revision_sha256'] and
            {k: importlib.metadata.version(k) for k in study.VERSIONS} == study.VERSIONS, 'revision or package drift')
    packages = Path(whisper.__file__).resolve().parent.parent
    for key, h in (study.manifest('source-hashes.json') | study.ASSETS).items():
        if key.startswith('whisper/'):
            require(contract.sha(packages/key) == h, 'Whisper source or asset drift')
    fresh = {}
    with t.inference_mode():
        probe.verify(fresh)
    study.check_gate(fresh['gate'])
    require(fresh['gate'] == doc['gate'], 'different host mel result; screen this host first')
    return {r['id']: path for r, path in contract.clips('debug')}


def load_base(build, synthetic):
    # Only the known .so may be imported, not Python code from an arbitrary build directory.
    require('_wmk' not in sys.modules and all(synthetic[k] == v for k, v in
            study.s.binaries(build, synthetic['arms']).items()), 'preloaded extension or binary drift')
    spec = importlib.util.spec_from_file_location('_wmk', build/'base'/study.s.SO)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules['_wmk'] = module


def ready(t, build, synthetic, doc, paths):
    require(tuple(paths) == study.DEBUG, 'wrong debug inventory')
    load_base(build, synthetic)
    engines, plans = study.pipelines(t, build, synthetic, doc['choice'])  # verified load_openai once
    require(study.encoded(plans) == study.encoded(doc['plans']), 'plan drift')
    engine = engines[ARM]

    def check_weights():
        params = engine.weights.params
        require(params is engines['base_short'].weights.params and
                dict(zip(study.s.INPUTS[:5], map(study.fingerprint, params), strict=True)) == doc['packed_sha256'],
                'packed weights drift')

    def clean():
        require(not any(m._forward_hooks for m in engine.model.modules()), 'stale model hooks')

    check_weights()
    expected = {(r['clip'], r['arm']): r for r in doc['replay']}
    clean()
    for clip, path in paths.items():
        anchor, ref = {}, None
        for arm in ('base_short', ARM):
            pipe = engines[arm]
            row, hashes = study.replay(t, pipe, path, anchor, clean)
            old = expected[clip, arm]
            require(study.decisions(pipe, row, ref) == old['result'] and hashes == old['tensors'], 'replay drift')
            ref = row
        anchor.clear()
        study.decisions(engine, engine.transcribe(path, mode='full', audit=True), ref)
        clean()
    check_weights()
    return engine, clean


def output(row):
    # Unlike the two debug fixtures, caller files can legitimately reach the selection cap.
    from wmk.transcriber import TranscriptionResult
    require(row['mode'] == 'full' and row['attention'] == 'stock', 'wrong decoding mode')
    result = TranscriptionResult.from_log(row, backend='openai', timings_ms={})
    require(row['tokens'] == result.decisions - int(result.stop_reason == 'eot'), 'inconsistent token count')
    return dict(text=result.text, stop_reason=result.stop_reason, decisions=result.decisions,
                truncated=result.truncated)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('build', 'screen', 'speech'):
        ap.add_argument('--'+name, type=Path, required=True)
    ap.add_argument('files', type=Path, nargs='+')
    a = ap.parse_args()
    require(all(path.is_file() for path in a.files), 'expected regular local audio files')
    synthetic, doc = receipts(a.build, a.screen, a.speech)
    import torch
    paths = host(torch, synthetic, doc)
    with torch.inference_mode():
        engine, clean = ready(torch, a.build, synthetic, doc, paths)
        for path in a.files:
            row = engine.transcribe(path.resolve(strict=True), mode='full')
            clean()
            print(json.dumps(output(row)), flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        reason = str(exc) if isinstance(exc, study.Rejected) else type(exc).__name__
        raise SystemExit('Development trial stopped: '+reason) from None
