"""CPU-safe experiment contract. No torch import, no device probing."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get('WMK_DATA', ROOT / '.data')).resolve()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.partial')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False) + '\n')
    temp.replace(path)


SPEC = read_json(ROOT / 'manifests/experiment.json')
MODELS = read_json(ROOT / 'manifests/models.json')


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def revision():
    if (ROOT / '.revision').exists():  # git archive, no repository metadata on a rented machine
        return (ROOT / '.revision').read_text().strip()
    return subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()


def role(name, capability, count):
    if tuple(capability) != (12, 0) or count != 1:
        raise ValueError('expected exactly one visible SM 120 device')
    if name == SPEC['device']:
        return 'release'
    if name.startswith('NVIDIA RTX PRO 6000 Blackwell'):
        return 'development'
    raise ValueError(f'unsupported SKU: {name}')


def clips(*splits):
    for row in read_json(ROOT / 'manifests/audio.json')['clips']:
        if row['split'] in splits:
            path = DATA / row['file']
            if sha(path) != row['sha256']:
                raise ValueError(f'clip checksum: {path}')
            yield row, path


def token_spec(tokenizer):
    t = tokenizer
    controls = [t.transcribe, t.translate, t.sot, t.sot_prev, t.sot_lm, t.no_speech]
    return dict(prompt=list(t.sot_sequence_including_notimestamps), eot=t.eot,
                first_only=t.encode(' ') + [t.eot], controls=sorted(controls),
                non_speech=list(t.non_speech_tokens),
                always=sorted(set(t.non_speech_tokens).union(controls)))


def check_audio(samples):
    if not 0 < samples <= SPEC['max_samples_16khz']:
        raise ValueError('one nonempty audio window of at most 30 seconds required')


def ranges(mode, layers=32):
    if mode == 'full':
        return [(0, layers)]
    if mode == 'layerwise':
        return [(i, 1) for i in range(layers)]
    raise ValueError(mode)


def resident_grid(sm_count, active_per_sm, blocks):
    if sm_count < 1 or active_per_sm < 1 or not 1 <= blocks <= sm_count * active_per_sm:
        raise ValueError('nonresident cooperative grid')
    return blocks


@dataclass
class Decisions:
    eot: int
    limit: int = SPEC['max_decisions']
    selected_ids: list[int] = field(default_factory=list, init=False)
    input_ids: list[int] = field(default_factory=list, init=False)
    positions: list[int] = field(default_factory=list, init=False)
    stop_reason: str | None = field(default=None, init=False)

    def __post_init__(self):
        if not 1 <= self.limit <= SPEC['max_decisions']:
            raise ValueError('invalid selection limit')

    def select(self, token: int) -> bool:
        """Return whether to consume this decision with another cached step."""
        if self.stop_reason or not 0 <= token < SPEC['vocab']:
            raise ValueError('invalid decision')
        self.selected_ids.append(token)
        if token == self.eot:
            self.stop_reason = 'eot'
        elif len(self.selected_ids) == self.limit:
            self.stop_reason = 'length'
        else:
            self.positions.append(4 + len(self.input_ids))
            self.input_ids.append(token)
            return True
        return False

    def log(self):
        if not self.stop_reason or len(self.positions) != len(self.selected_ids) - 1:
            raise ValueError('unfinished or inconsistent log')
        return dict(positions=self.positions, input_ids=self.input_ids, selected_ids=self.selected_ids,
                    stop_reason=self.stop_reason, decisions=len(self.selected_ids), steps=len(self.positions))
