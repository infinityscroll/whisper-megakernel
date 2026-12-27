"""Synthetic only. No paths, audio, identities or transcripts from the protected trial."""
from collections import Counter, defaultdict
import json

import pytest

from bench import client_corpus
from bench.client_plan import PLAN, blocks, guard_split
from wmk.contract import MODELS, sha, read_json, write_json


def test_protect_evaluation_on_both_build_ids_and_recheck_offline(tmp_path, monkeypatch):
    base = dict(device=PLAN['development_device'], role='development', revision='a'*40)
    for name in ('_vox', '_wmk'):
        root = tmp_path / name / '.build/current'
        root.mkdir(parents=True)
        (root / (name + '.so')).write_bytes(name.encode())
    wmk = dict(**base, preset='ordered', model_revisions={k: v['revision'] for k, v in MODELS.items()}, plan={})
    vox = dict(**base, model_revision=client_corpus.LOCK['vox_model_revision'], delay_ticks=6, factor=3,
               verified_sha256={'model.safetensors': client_corpus.LOCK['vox_checkpoint_sha256']},
               plan=dict(file_policy=3, phases=0))
    for name, report in [('_vox', vox), ('_wmk', wmk)]:
        ext = tmp_path / name / '.build/current' / (name + '.so')
        report.update(root=str(tmp_path / name), binary_sha256=sha(ext), extension=str(ext))
    monkeypatch.setenv('WMK_VOX_DOCTOR', str(tmp_path / 'doctor.json'))
    write_json(tmp_path / 'doctor.json', vox)
    write_json(tmp_path / 'qualification.json', dict(live=wmk))
    write_json(tmp_path / 'evidence.json', {'fixture': True})
    ack = f"NO_TUNING:{wmk['binary_sha256']}:{vox['binary_sha256']}"
    for bad in (None, 'yes', ack.replace(wmk['binary_sha256'], '0'*64), ack.replace(vox['binary_sha256'], 'f'*64)):
        with pytest.raises(ValueError, match='BOTH'):
            client_corpus.confirm(wmk, vox, bad)
    with pytest.raises(ValueError, match='not authorized'):
        guard_split('test', wmk)
    with pytest.raises(ValueError, match='not authorized'):
        guard_split('accented', dict(wmk, role='release', preset='portable'))
    # Missing acknowledgment: no corpus paths configured, no reference lookup permitted yet.
    monkeypatch.delenv('WMK_FREEZE_ACK', raising=False)
    with pytest.raises(ValueError, match='BOTH'):
        client_corpus.freeze(tmp_path, tmp_path, dict(live=wmk))
    assert not (tmp_path / 'freeze.json').exists()
    monkeypatch.setenv('WMK_FREEZE_ACK', ack)
    monkeypatch.setenv('WMK_ACCENTED', str(tmp_path))
    manifest = tmp_path / 'fixture.json'
    monkeypatch.setenv('WMK_ACCENTED_MANIFEST', str(manifest))
    rows = []
    for i in range(2):
        ref = tmp_path / f'{i}.json'
        ref.write_text(json.dumps([dict(word='fixture', end_sample=19)]))
        audio = tmp_path / f'{i}.wav'
        audio.write_bytes(b'at rest only')
        rows.append(dict(group='accented', split='evaluation', speaker=str(i), id=str(i), samples=20,
                         reference=ref.name, reference_sha256=sha(ref), file=audio.name, wav_sha256=sha(audio),
                         words=1, last_end_sample=19))
    write_json(manifest, dict(clips=rows + [dict(group='meeting')]))
    monkeypatch.setitem(client_corpus.LOCK, 'live_manifest_sha256', sha(manifest))
    monkeypatch.setitem(client_corpus.LOCK, 'speakers', 2)
    clips = client_corpus.freeze(tmp_path, tmp_path, dict(live=wmk))
    assert set(clips) == {'0', '1'} and not list((tmp_path / 'references').glob('*.wav'))
    assert clips == client_corpus.check_frozen(tmp_path, dict(live=wmk))
    assert read_json(tmp_path / 'freeze.json')['ack'] == ack
    (tmp_path / 'references/0.json').write_text('[]')
    with pytest.raises(ValueError, match='changed word reference'):
        client_corpus.check_frozen(tmp_path, dict(live=wmk))


def test_odd_cohort_still_balances_each_speakers_predecessors():
    histograms = defaultdict(Counter)
    for _, steps in blocks('accented', range(27)):
        for r in steps:
            if r['stage'] == 'timed':
                histograms[tuple(r['pair']), r['clip_id'], r['scope']][r['mode'], r['predecessor']] += 1
    assert len(histograms) == 27 * 9
    assert all(sorted(counts.values()) == [1]*4 for counts in histograms.values())
