"""CPU replay of the archived PRO study and its separate whisper.cpp crossover.

PYTHONPATH=python:. .venv/bin/python -m tools.verify_heldout

Uses the frozen readers, including their source gates. No audio, model, hardware
or normalization replay: scoring takes the logged normalized strings as input.
"""
from bench import cpp_speakers
from bench.client_corpus import check_frozen
from bench.client_plan import PLAN, require
from bench.client_study import finish
from integrations.whisper_cpp.prepare import PINS, pins
from wmk.contract import ROOT, read_json, sha

BOARD = ROOT / 'results/live/board-b'


def check_workers(workers, live):
    require([w['mode'] for w in workers] == ['whisper.cpp', 'wmk-openai', 'wmk-openai', 'whisper.cpp'],
            'wrong launch order or missing worker')
    for w in workers:
        if w['mode'] == 'whisper.cpp':
            require(w['device'] == live['device'] == PLAN['development_device'] and
                    w['threads'] == 4 and w['flash_attn'] is True and w['ftype'] == 1 and
                    w['version'] == '1.9.6' and w['cuda_weight_mb'] > 0, 'wrong native worker')
        else:
            keys = ('device', 'role', 'visible_gpus', 'compute_capability', 'revision',
                    'binary_sha256', 'plan', 'preset')
            require(w['build'] == {k: live[k] for k in keys} and w['frontend'] == 'short' and
                    w['decoder'] == 'full' and not w['modules']['faster_whisper'], 'wrong client worker')


def verify():
    primary, secondary = BOARD / 'short-study', BOARD / 'independent'
    state = read_json(primary / 'evidence.json')
    require(state['command'] == 'pro-accented', 'not the protected PRO study')
    finish(primary, state)
    proof = read_json(primary / 'qualification.json')
    clips = check_frozen(primary, proof)
    digests = {name: sha(secondary / name) for name in ('0.jsonl', '1.jsonl')}
    index = read_json(BOARD / 'independent-index.json')
    files = {**digests, 'evidence.json': sha(secondary / 'evidence.json')}
    require(index['sha256'] == {f'independent/{k}': v for k, v in files.items()} and
            index['identity']['wmk'] == proof['live']['revision'], 'secondary archive drift')
    record = read_json(secondary / 'evidence.json')
    require(record['raw'] == digests and record['status'] == 'COMPLETE' and
            record['smoke'] is False and record['math_qualified'] is False and
            record['application'] == proof['application'] == 'short' and
            record['source_sha'] == sha(ROOT / 'bench/cpp_speakers.py') and
            record['debug_prior'] == sha(primary / 'qualification.json'), 'secondary provenance drift')
    build = record['build']
    reference = PINS['checkpoints']['ggml_reference']['sha256']['ggml-large-v3.bin']
    require(all(build[k] == v for k, v in pins().items()) and build['published_ggml_bytes_match'] is True
            and build['ggml_sha256'] == reference, 'secondary build or model drift')
    check_workers(record['workers'], proof['live'])
    summary = cpp_speakers.audit(secondary, clips, proof['application'], smoke=False)
    require(summary == record['summary'], 'secondary score drift')
    return summary


if __name__ == '__main__':
    for scope, result in verify().items():
        print(f"whisper.cpp secondary {scope}: {result['reduction']:.2%} reduction, "
              f"{result['wer_delta_pp']:+.3f} pp WER (not math-qualified)")
