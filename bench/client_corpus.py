"""Optional protected PRO evaluation. No imports from another checkout; never download or tune."""
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
from shutil import copyfile

from wmk.contract import MODELS, read_json, sha, write_json
from .client_plan import MANIFEST, PLAN, require
from .report import bound

LOCK = PLAN['protected_pro_evaluation']


def setting(key):
    path = Path(os.environ.get(key, ''))
    require(path.is_absolute(), f'set {key} to an absolute path')
    return path


def confirm(wmk, vox, ack):
    for data in (wmk, vox):
        require(data['role'] == 'development' and data['device'] == PLAN['development_device'] and
                re.fullmatch('[0-9a-f]{40}', data['revision']) and re.fullmatch('[0-9a-f]{64}', data['binary_sha256']),
                'not a pinned PRO build')
    require(wmk['preset'] == 'ordered' and wmk['model_revisions'] == {k: v['revision'] for k, v in MODELS.items()}
            and vox['model_revision'] == LOCK['vox_model_revision'] and vox['delay_ticks'] == 6
            and vox['verified_sha256']['model.safetensors'] == LOCK['vox_checkpoint_sha256']
            and vox['factor'] == 3 and vox['plan']['file_policy'] == 3 and vox['plan']['phases'] == 0,
            'unmatched model revision or build settings')
    require(ack == f"NO_TUNING:{wmk['binary_sha256']}:{vox['binary_sha256']}",
            'WMK_FREEZE_ACK must bind BOTH frozen binaries before protected evaluation')


def freeze(out, prior, proof):
    """Call only after validating the previous pro-debug record and the currently loaded binary."""
    wmk = proof['live']
    old = read_json(prior / 'qualification.json')['live']
    require(bound(old, wmk) and old['plan'] == wmk['plan'], 'changed Whisper build since pro-debug')
    doctor = setting('WMK_VOX_DOCTOR')
    vox = read_json(doctor)
    ack = os.environ.get('WMK_FREEZE_ACK')
    confirm(wmk, vox, ack)
    for info, prefix in ((wmk, '_wmk'), (vox, '_vox')):
        path = Path(info['extension'])
        current = Path(info['root']) / '.build/current' / path.name
        require(path.name.startswith(prefix + '.') and path.suffix == '.so' and current.resolve(strict=True) == path
                and sha(path) == info['binary_sha256'], 'changed extension since qualification')
    fields = ('device', 'role', 'revision', 'binary_sha256')
    write_json(out / 'freeze.json', dict(ack=ack, application=proof.get('application', 'plain'), frozen_utc=datetime.now(timezone.utc).isoformat(),
               protocol_sha256=sha(MANIFEST), prior_debug_sha256=sha(prior / 'evidence.json'),
               vox_doctor_sha256=sha(doctor), whisper={k: wmk[k] for k in (*fields, 'preset', 'model_revisions')},
               voxtral={k: vox[k] for k in (*fields, 'model_revision', 'verified_sha256', 'factor', 'plan', 'delay_ticks')}))
    refs = out / 'references'
    refs.mkdir()
    manifest = setting('WMK_ACCENTED_MANIFEST')
    require(sha(manifest) == LOCK['live_manifest_sha256'], 'unexpected live corpus')
    copyfile(manifest, refs / 'live-corpus.json')
    return exported(refs, audio_root=setting('WMK_ACCENTED'))


def check_frozen(out, proof):
    record = read_json(out / 'freeze.json')
    confirm(record['whisper'], record['voxtral'], record['ack'])
    require(record.get('application','plain')==proof.get('application','plain'), 'changed frozen application')
    require(bound(record['whisper'], proof['live']) and record['protocol_sha256'] == sha(MANIFEST), 'freeze drift')
    return exported(out / 'references')


def exported(refs, *, audio_root=None):
    """Archive the small locked references, never copy waveforms. CPU replay needs no external checkout."""
    manifest = refs / 'live-corpus.json'
    require(sha(manifest) == LOCK['live_manifest_sha256'], 'changed live corpus lock')
    rows = [r for r in read_json(manifest)['clips'] if r['group'] == LOCK['group']]
    require(len(rows) == len({r['speaker'] for r in rows}) == len({r['id'] for r in rows}) == LOCK['speakers'],
            'all protected speakers required')
    clips = {}
    for row in rows:
        require(row['split'] == 'evaluation' and 0 < row['samples'] <= 480000, 'wrong split or oversized clip')
        path = refs / row['reference']
        if audio_root is not None:
            require(sha(audio_root / row['file']) == row['wav_sha256'], 'changed WAV')
            copyfile(audio_root / row['reference'], path)
        require(sha(path) == row['reference_sha256'], 'changed word reference')
        words = json.loads(path.read_bytes())
        ends = [t['end_sample'] for t in words]
        require(len(ends) == row['words'] and ends[-1] == row['last_end_sample'] <= row['samples']
                and all(type(t) is int and t > prev for t, prev in zip(ends, [0] + ends)), 'changed alignment')
        clips[row['id']] = dict(**row, duration_s=row['samples'] / 16000, sha256=row['wav_sha256'],
                                text=' '.join(t['word'] for t in words))
    return clips
