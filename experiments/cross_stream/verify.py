"""Recompute the published development comparison on CPU, without model files."""
from hashlib import sha256
import json
from pathlib import Path

if __package__:
    from . import native, speech, synth, trace
else:
    import native
    import speech
    import synth
    import trace  # this file's directory must be first, not the stdlib 'trace'

HERE = Path(__file__).resolve().parent
RECORD = HERE.parents[1] / 'results' / 'cross_stream'
SOURCE = '4d0fa991ca7faf82b6fd59533d4dd5ea5559b440'
NAMES = ['base', 'packed', 'async4', 'async6', 'pipe4', 'pipe6']
COUNTER = 'f466f91bed8e0f8ab1d7f3a2a0a6743cd24138c4a1de549d33a7216e7c110c3d'
require = synth.require


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def check_trace(out, raw):
    # The observer validated and then discarded individual CUPTI buffers on the
    # GPU host. Check its exact receipt and the bindings here, not the buffers.
    data = (out / 'trace/trace.json').read_bytes()
    require((out / 'trace/SHA256SUMS').read_bytes() == synth.sums({'trace.json': data}), 'CUPTI checksum')
    rows = {}
    for name in NAMES:
        info = raw['attributes'][name]
        rows[name] = dict(
            grid=info['grid'], threads=info['threads'], active_per_sm=info['active_per_sm'],
            direct=dict(cooperative_calls=1, kernels=1, regular_calls=0),
            layerwise=dict(cooperative_calls=32, kernels=32, regular_calls=0),
            direct_plus_extra=dict(cooperative_calls=1, kernels=2, regular_calls=1, extra_kernel_rejected=True),
        )
    expected = dict(
        status='PASS', scope=trace.__doc__, shape=list(synth.LARGE), position=32,
        cupti_api_version=130202, counter_sha256=COUNTER, script_sha256=digest(HERE / 'trace.py'),
        counter_source_sha256=digest(HERE / 'trace_counter.cpp'),
        screen_sha256={k: digest(out / 'full' / k) for k in speech.SCREEN},
        build_sha256=raw['build_sha256'], binary_sha256=raw['binary_sha256'],
        plan_sha256={n: synth.digest(synth.encoded(raw['attributes'][n])) for n in NAMES},
        arms=rows, dropped=0, copies=0, memsets=0, graph_nodes=0, uncorrelated=0, output_hashes_match=True,
    )
    require(synth.encoded(expected) == data, 'CUPTI result, build or screen drift')


def inventory(out):
    index = out / 'INDEX.sha256'
    paths = sorted(out.rglob('*'))
    require(not any(p.is_symlink() for p in paths), 'link in archive')
    actual = ''.join(f'{digest(p)}  {p.relative_to(out).as_posix()}\n' for p in paths
                     if p.is_file() and p != index)
    require(digest(index) == '43fec3d9ea0bec75682a52b727b4cc736b34d2e561fb96e7c01ed54c785b724e'
            and actual.encode() == index.read_bytes(), 'different development archive')
    ev = read(out / 'evidence.json')
    require(ev['source'] == SOURCE and not ev['release_qualified'] and ev['hardware'] == synth.DEVICE
            and all(v['exit_status'] == 0 for v in ev['stages'].values()), 'different run')
    require(digest(HERE / 'codegen.json') == ev['compiler_receipt_sha256']
            and digest(HERE / 'programs.json') == '51d8ca9619df1b455e8e64c30e86da93f0ccfa442bf61d6f69859f1925d77b30'
            and digest(HERE / 'probe.cpp') == ev['canary']['source_sha256'], 'native evidence changed')
    for name, h in ev['frontend_pilots'].items():
        require(digest(HERE.parent / 'mel_exact' / name) == h, 'frontend pilot changed')
    arms = read(HERE / 'codegen.json')['arms']
    programs = read(HERE / 'programs.json')
    require(ev['canary']['cubin_sha256'] == [dict(arm=n, image_sha256=arms[n]['cubin_sha256'])
                                            for n in NAMES], 'canary order or image')
    for name in NAMES:
        disabled = 44 if name in ('base', 'packed') else 50
        require(programs[name][native.SYMBOL]['words'] == arms[name]['instructions'] + disabled,
                'instruction count')
    passed = (out / 'canary.txt').read_text().splitlines()
    require(len(passed) == 6 and len(set(passed)) == 1 and passed[0].startswith('PASS range=[0,1) p=32 '),
            'layer-zero canary')
    for tool in ('memcheck', 'initcheck', 'synccheck', 'racecheck'):
        summary = ('RACECHECK SUMMARY: 0 hazards displayed (0 errors, 0 warnings)'
                   if tool == 'racecheck' else 'ERROR SUMMARY: 0 errors')
        require((out / (tool+'.txt')).read_text().splitlines() ==
                ['========= COMPUTE-SANITIZER', *passed, '========= '+summary], 'incomplete '+tool)


def verify(out=RECORD):
    inventory(out)
    machine = read(out / 'host.json')
    require(machine['device'] == synth.DEVICE and machine['torch'] == synth.STACK['torch']
            and machine['cuda'] == synth.STACK['cuda'] and 'sm_120' in machine['arch_list'], 'host')
    for name in ('smoke', 'full'):
        folder = out / name
        require(not (folder / 'incomplete.json').exists(), 'incomplete screen')
        result = synth.read(folder)
        require(result['smoke'] is (name == 'smoke') and not result['excluded'] and result['eligible'] == NAMES,
                'different arms, scope or failed parity')
        rec = read(folder / 'run.json')
        require(rec['manifest_json'].encode() == (HERE / 'codegen.json').read_bytes(), 'different build')
        require(machine['sm_count'] == rec['sm_count'], 'device count')
    smoke, raw = (read(out / run / 'run.json') for run in ('smoke', 'full'))
    for key in ('inputs', 'attributes', 'binary_sha256', 'stack'):
        require(smoke[key] == raw[key], 'different smoke '+key)
    check_trace(out, raw)
    files = speech.check(out / 'speech', original=out / 'full')
    source_id = synth.digest((SOURCE+'\n').encode())
    require(read(out / 'speech/run.json')['metadata']['revision_sha256'] == source_id, 'speech revision')
    require(files['selection']['label'] == 'selected' and files['selection']['measured'] == 'pipe6'
            and files['files'] == 96, 'selection or visit count')
    return files


if __name__ == '__main__':
    found = verify()
    print('Development records: all 6 arms, CUPTI receipt, 96 files (2 debug clips). Not a CUDA run.')
    for contrast, row in found['contrasts'].items():
        lo, hi = row['paired_95_pct']
        print(f"{contrast}: {row['median_reduction_pct']:.3f}% [{lo:.3f}, {hi:.3f}]")
