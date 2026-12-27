"""Frozen, CPU-only contract for the new process-isolated study. Not the historical order."""
from itertools import product
from random import Random

from wmk.contract import ROOT, SPEC, read_json, role, sha
from wmk.options import FASTER
from .report import DRAWS, SEED, bound, decision_log_ok, launch_summary


def require(condition, message):
    if not condition:
        raise ValueError(message)

MANIFEST = ROOT / 'manifests/client-study.json'
PLAN = read_json(MANIFEST)
ENCODERS = PLAN['candidate_encoders']
TOKENS = read_json(ROOT / 'manifests/tokens.json')
STOCK, DIRECT = PLAN['controls']
PAIRS = list(product(ENCODERS, PLAN['controls'])) + [tuple(PLAN['endpoint_pair'])]
CAP = SPEC['max_decisions']


def check_manifest():
    for key in ('audio', 'tokens', 'models', 'experiment'):
        require(sha(ROOT / f'manifests/{key}.json') == PLAN[key + '_sha256'], f'changed {key} manifest')
    require(sha(ROOT / 'python/wmk/options.py') == PLAN['options_sha256'] and
            sha(ROOT / 'tests/tolerances.json') == PLAN['tolerances_sha256'], 'settings or tolerance drift')
    require((PLAN['speaker_draws'], PLAN['bootstrap_seed'], PLAN['confidence']) == (DRAWS, SEED, .95)
            and PLAN['warmups_per_clip'] == 1 and PLAN['process_repeats'] == 2
            and PLAN['timed_pairs_per_clip'] == SPEC['timed_passes'] and CAP == 224
            and FASTER['max_new_tokens'] is None, 'changed protocol')


def cases(split):
    require(split in ('debug', 'test'), 'unknown split')
    rows = [r for r in read_json(ROOT / 'manifests/audio.json')['clips'] if r['split'] == split]
    n = PLAN['speakers'] if split == 'test' else 2
    require(len(rows) == len({r['id'] for r in rows}) == len({r['speaker'] for r in rows}) == n,
            'one clip per speaker required')
    return {r['id']: r for r in rows}


def blocks(split, ids):
    """Each block = two new workers; the warmup is the lead-in to a balanced ABBA sequence."""
    ids = tuple(ids)
    require(split in ('debug', 'test', 'accented') and len(set(ids)) == len(ids) > 0, 'unexpected split or duplicate ID')
    count = {'debug': 1, 'test': PLAN['timed_pairs_per_clip'],
             'accented': PLAN['protected_pro_evaluation']['timed_pairs_per_clip']}[split]
    seed = str(PLAN['order_seed']) + split
    for repeat in range(1 if split == 'debug' else PLAN['process_repeats']):
        rng = Random(seed + str(repeat))
        pairs = PAIRS.copy()
        rng.shuffle(pairs)
        for a, b in pairs:
            launch = [a, b]
            rng.shuffle(launch)
            previous = launch[-1]  # each worker's first request is a cold debug file
            requests = []
            scopes = ['endpoint'] if b in ENCODERS else PLAN['scopes']
            for scope in scopes:
                # Randomly assign half the clips to each starting arm. Complement on the repeat.
                order = sorted(ids)
                Random(seed + a + b + scope).shuffle(order)
                first = set(order[::2])
                rng.shuffle(order)
                for cid in order:
                    for rep in range(-1, count):
                        flip = ((cid in first) + rep + repeat) % 2
                        for pos, name in enumerate((b, a) if flip else (a, b)):
                            requests.append(dict(pair=[a, b], repeat=repeat, scope=scope, clip_id=cid,
                                                 rep=rep, order=pos, mode=name, predecessor=previous,
                                                 stage='warmup' if rep < 0 else 'timed'))
                            previous = name
            if b == STOCK:
                # A separate diagnostic pass, never the warmup or a timed or cold row.
                for cid in sorted(ids):
                    requests.append(dict(pair=[a, b], repeat=repeat, scope='file', clip_id=cid,
                                         rep=None, order=None, mode=a, predecessor=previous, stage='profile'))
                    previous = a
            yield launch, requests


def cold_request(name, block):
    return dict(mode=name, stage='cold', scope='file', clip_id=next(iter(cases('debug'))),
                pair=block[0]['pair'], repeat=block[0]['repeat'])


def preset(target):
    return {'release': PLAN['preset'], 'development': PLAN['development_preset']}[target]


def guard_split(split, live):
    allowed = {'release': ('debug', 'test'), 'development': ('debug', 'accented')}
    require(split in allowed[live['role']] and live['preset'] == preset(live['role']), 'split not authorized for device')


def check_release(env, live, checks, traces, *, target='release'):
    """The development opt-in never satisfies a release gate, even with the same SM version."""
    device = PLAN['device'] if target == 'release' else PLAN['development_device']
    require(role(env['device'], env['compute_capability'], env['visible_gpus']) == env['role'] == live['role'] == target
            and env['device'] == device and (target == 'development' or env['pinned_release_stack'] is True)
            and bound(live, env) and live['plan'] == env['hardware'] and live['preset'] == preset(target),
            'wrong device, build, stack or role')
    require(env['math'] == live['math'] and env['sources'] == live['sources'] and
            env['options']['faster-whisper'] == FASTER and not any(env['math'][k] for k in
            ('tf32', 'cudnn_tf32', 'fp16_accumulation', 'reduced_precision_reduction')), 'math or source drift')
    h = env['hardware']
    factor = 1 if target == 'release' else 3
    require(h['cooperative'] and not h['clock_probe'] and h['binary_version'] == 120 and h['active_per_sm'] >= factor
            and h['grid'] == factor * h['sm_count'] > 0 and h['grid_factor'] == factor, 'ineligible or instrumented grid')
    require(checks['status'] == 'PASS' and bound(checks, env) and checks['release_recheck'] is True
            and checks['bitwise_partition_match'] is True and checks['failures'] == [] and
            checks['gates'] == read_json(ROOT / 'tests/tolerances.json')['real'], 'numerical qualification')
    debug = cases('debug')
    for name in ('full', 'reference', 'layerwise'):
        _, ok = launch_summary(traces[name], name, env, {c['sha256'] for c in debug.values()})
        require(ok, 'bad launch proof: ' + name)
    require(bound(traces['positive'], env) and traces['positive']['scope'] == 'fixture'
            and traces['positive']['status'] == 'PASS' and traces['negative']['status'] == 'FAIL'
            and traces['negative']['error'] == 'wrong layer range count for mode', 'probe mismatch')
    oracle = {}
    for cid in debug:
        entry = checks['clips'][cid]
        expected = {(mode, kind, p) for mode in ('full', 'layerwise') for kind, positions in
                    [('identical', SPEC['positions']), ('chain', range(4, 4 + SPEC['chain_steps']))] for p in positions}
        require(len(entry['replay']) == len(expected) and all(not r['failed'] for r in entry['replay'])
                and {(r['mode'], r['kind'], r['p']) for r in entry['replay']} == expected,
                'incomplete debug replay or chain')
        ref, = [r for r in entry['audio'] if r['attention'] == 'stock' and r['mode'] == 'reference']
        require(decision_log_ok(ref), 'bad debug oracle')
        oracle[cid] = [ref['text'], ref['selected_ids'], ref['stop_reason']]
    return oracle


def direct_options(max_length):
    # Same CT2 generation policy as bench.ct2_bridge; do NOT set max_new_tokens=224.
    require(max_length == 448 and len(TOKENS['prompt']) == 4, 'wrong CT2 context or prompt')
    return dict(beam_size=1, patience=1, length_penalty=1., repetition_penalty=1., no_repeat_ngram_size=0,
                max_length=max_length, return_scores=True, return_no_speech_prob=True, suppress_blank=True,
                suppress_tokens=TOKENS['always'].copy(), max_initial_timestamp_index=50)


APPLICATIONS = {'plain': ('eager', 'full'), 'short': ('short', 'full'), 'prefill': ('graph', 'full'),
                'all-graphs': ('graph', 'graph32')}


def application(name, selected):
    require(selected in APPLICATIONS, 'unknown client application')
    return APPLICATIONS[selected if name == 'wmk-openai' else 'plain']


def check_output(name, out, *, selected_app='plain'):
    ids = out['output_ids']
    require(isinstance(out['text'], str) and isinstance(ids, list) and len(ids) <= CAP and
            all(type(t) is int and 0 <= t < SPEC['vocab'] for t in ids), 'invalid output')
    if name in ENCODERS:
        selected = out['selected_ids']
        front, decoder = application(name, selected_app)
        require(out['backend'] == ENCODERS[name] and out['mode'] == decoder
                and out.get('frontend', 'eager') == front and out['prompt'] == TOKENS['prompt']
                and out['cap'] == CAP and decision_log_ok(out) and out['truncated'] is (out['stop_reason'] == 'length')
                and len(selected) == out['decisions'] == out['steps'] + 1
                and selected == ids + ([] if out['truncated'] else [TOKENS['eot']])
                and all(t not in TOKENS['always'] for t in selected) and selected[0] not in TOKENS['first_only'],
                'backend, suppression or decision mismatch')
    else:
        require(name in PLAN['controls'] and out['stop_reason'] == 'unobservable'
                and all(out[k] is None for k in ('selected_ids', 'decisions', 'truncated', 'steps')),
                'package decisions are not observable')
