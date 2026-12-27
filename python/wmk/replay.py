"""Portable NumPy replay files; cross K/V and features are stored once per clip."""
from pathlib import Path

import numpy as np

from .contract import sha, write_json, read_json


class Replays:
    def __init__(self, base, clip):
        self.path = Path(base) / clip
        self.index = self.path / 'index.json'

    def start(self, metadata, *, features, cross):
        self.path.mkdir(parents=True, exist_ok=True)
        if self.index.exists():
            raise FileExistsError(f'replay already exists: {self.path}; use a new run directory')
        self.meta = dict(format='wmk-replay-v1', source=metadata, files={})
        self._save('common', features=features, cross=cross)

    def _save(self, key, **arrays):
        dest = self.path / f'{key}.npz'
        if any(np.asarray(a).dtype.hasobject for a in arrays.values()):
            raise ValueError('object arrays forbidden')
        with dest.open('xb') as f:
            np.savez(f, **arrays)
        self.meta['files'][key] = sha(dest)
        write_json(self.index, self.meta)

    def append(self, p, *, prefix, prior, updated, hidden, raw, selected, margin, forced):
        # prefix includes the current input; prior contains exactly p rows per layer.
        if not 4 <= p < 448 or len(prefix) != p+1 or prior.shape[2] != p:
            raise ValueError('replay position')
        if p >= 4 + 224 - 1 and not forced:
            raise ValueError('unlabelled forced position')
        self._save(str(p), prefix=np.asarray(prefix, np.int64), prior=prior, updated=updated,
                   hidden=hidden, raw=raw, selected=selected, margin=margin, forced=forced)

    def read(self, key):
        meta = read_json(self.index)
        file = self.path / f'{key}.npz'
        if meta['format'] != 'wmk-replay-v1' or meta['files'][str(key)] != sha(file):
            raise ValueError('replay format or checksum mismatch')
        with np.load(file, allow_pickle=False) as archive:
            return dict(archive)


def error(a, b):
    """Return maximum, RMSE and coordinate. A non-finite comparison always fails."""
    a, b = np.asarray(a), np.asarray(b)
    if a.shape != b.shape or a.size == 0:
        raise ValueError('shape mismatch or empty comparison')
    d = a.astype(np.float64) - b.astype(np.float64)
    if not np.isfinite(d).all():
        raise FloatingPointError('non-finite replay output')
    ix = np.unravel_index(abs(d).argmax(), d.shape)
    return {'max_abs': float(abs(d[ix])), 'rmse': float(np.sqrt(np.mean(d*d))),
            'worst': [int(i) for i in ix]}


def compare(got, ref, gates):
    metrics, failed = {}, []
    for key in ('updated', 'hidden', 'raw'):
        metrics[key] = err = error(got[key], ref[key])
        gate = dict(updated='kv', hidden='hidden', raw='logits')[key] + '_max_abs'
        if gates[gate] is None:
            raise ValueError('calibration required before release testing')
        if err['max_abs'] > gates[gate]:
            failed.append(key)
        if key != 'raw':
            delta = np.abs(got[key].astype(float) - ref[key].astype(float))
            bad = np.argwhere(delta > gates[gate])
            err['first_failure'] = bad[0].tolist() if len(bad) else None
            err['layer_max_abs'] = delta.reshape(len(delta), -1).max(axis=1).tolist()
    a, b = (row['hidden'].astype(np.float64) for row in (got, ref))
    cos = np.sum(a*b, axis=1) / np.maximum(1.e-30, np.linalg.norm(a, axis=1)*np.linalg.norm(b, axis=1))
    metrics['min_cosine'] = float(cos.min())
    if not metrics['min_cosine'] > gates['hidden_cosine_min_exclusive']:
        failed.append('cosine')
    metrics.update(reference=int(ref['selected']), actual=int(got['selected']),
                   margin=float(ref['margin']))
    if got['selected'] != ref['selected'] and ref['margin'] > gates['argmax_margin_exclusive']:
        failed.append('argmax')
    return dict(**metrics, failed=failed)
