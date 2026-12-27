"""Fetch only the doctor's dev-clean fixture. No test-clean downloads or reselection."""
import os
from pathlib import Path

from wmk.contract import DATA, ROOT, read_json
from wmk.data import _cached, _speech, _verified_archive


def main():
    if not Path(os.environ.get('WMK_DATA', '')).is_absolute():
        raise ValueError('set an absolute WMK_DATA before launch')
    row = next(r for r in read_json(ROOT / 'manifests/audio.json')['clips'] if r['split'] == 'debug')
    if row['source'] != 'dev-clean' or row['id'] != '174-84280-0009' or row['file'] != 'audio/174-84280-0009.flac':
        raise ValueError('unexpected debug fixture')
    path = DATA / row['file']
    if not _cached(DATA, row):
        with _verified_archive('dev-clean', None) as stream:
            actual, payload = next(_speech(stream, 'dev-clean', [(row['id'], 'debug')]))
        if actual != row:
            raise ValueError('debug fixture differs from manifests/audio.json')
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open('xb') as f:
            f.write(payload)
        _cached(DATA, row)
    print('verified', path, row['sha256'])


if __name__ == '__main__':
    main()
