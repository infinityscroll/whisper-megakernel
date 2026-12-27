"""A speaker-disjoint *development* check. Never load the desktop test-clean set here."""
import argparse
from pathlib import Path

from .contract import DATA, ROOT, read_json, write_json
from .data import (_cached, _filename, _members, _rank, _samples, _speech, _verified_archive,
                   ARCHIVES, MANIFEST, RATE, SEED)

HOLDOUT = ROOT / 'manifests/pro-holdout.json'


def select(stream, excluded):
    eligible = {}
    for file, data in _members(stream, 'dev-clean'):
        if not file.endswith('.flac'):
            continue
        uid = file[:-5]
        speaker = uid.split('-')[0]
        if speaker in excluded or _samples(data.read(42)) > RATE * 30:
            continue
        eligible.setdefault(speaker, []).append(uid)
    speakers = sorted(eligible, key=_rank)[:32]
    if len(speakers) != 32:
        raise ValueError('not enough disjoint dev speakers')
    return [(min(eligible[s], key=_rank), 'pro-holdout') for s in speakers]


def validate(rows, excluded):
    if len(rows) != 32 or len({r['speaker'] for r in rows}) != len(rows):
        raise ValueError('expected one clip per speaker')
    for r in rows:
        if (r['speaker'] in excluded or r['speaker'] != r['id'].split('-')[0] or
                r['source'] != 'dev-clean' or r['split'] != 'pro-holdout' or
                r['file'] != _filename(r['id']) or not 0 < r['samples'] <= RATE * 30 or
                r['duration_s'] != r['samples'] / RATE):
            raise ValueError('invalid or overlapping holdout')


def prepare(archives=None, freeze=False, include_debug=False):
    original = read_json(MANIFEST)
    excluded = {r['speaker'] for r in original['clips']}
    rows = [] if freeze else read_json(HOLDOUT)['clips']
    extra = [r for r in original['clips'] if r['split'] in ('calibration', 'debug')] if include_debug else []
    if not freeze:
        validate(rows, excluded)
        edge_rows = [r for r in original['clips'] if r['split']=='edge'] if include_debug else []
        if all(_cached(DATA, r) for r in rows + extra + edge_rows):
            return rows
    with _verified_archive('dev-clean', archives) as stream:
        chosen = select(stream, excluded) if freeze else [(r['id'], r['split']) for r in rows]
        items = list(_speech(stream, 'dev-clean', chosen + [(r['id'], r['split']) for r in extra]))
    found = [r for r, _ in items[:32]]
    validate(found, excluded)
    if (not freeze and rows != found) or [r for r, _ in items[32:]] != extra:
        raise ValueError('public audio archive does not match manifests')
    if freeze:
        write_json(HOLDOUT, dict(schema='wmk.pro-holdout.v1', seed=SEED,
                   license_url=original['license_url'], librispeech=original['librispeech'],
                   archive=ARCHIVES['dev-clean'], clips=found))
    (DATA/'audio').mkdir(exist_ok=True, parents=True)
    for r, audio in items:
        if not _cached(DATA, r):
            with (DATA/r['file']).open('xb') as f:
                f.write(audio)
            _cached(DATA, r)
    if include_debug:
        from .data import _edges
        for r, audio in _edges():
            if r not in original['clips']:
                raise ValueError('edge fixture changed')
            if not _cached(DATA, r):
                with (DATA/r['file']).open('xb') as f:
                    f.write(audio)
    return found


def files():
    rows = read_json(HOLDOUT)['clips']
    validate(rows, {r['speaker'] for r in read_json(MANIFEST)['clips']})
    for r in rows:
        if not _cached(DATA,r):
            raise FileNotFoundError(r['file'])
        yield r,DATA/r['file']


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--archives', type=Path)
    ap.add_argument('--freeze', action='store_true')
    ap.add_argument('--include-debug', action='store_true')
    opts = ap.parse_args()
    rows=prepare(opts.archives,opts.freeze,opts.include_debug)
    print(f"{len(rows)} disjoint dev speakers, {sum(r['duration_s'] for r in rows):.2f} s; desktop test set untouched")
