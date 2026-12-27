"""Prepare the doctor's dev-clean fixture, or both debug fixtures for the CPU mel gate."""
import argparse
import os
from pathlib import Path

from wmk.contract import DATA, ROOT, read_json
from wmk.data import _cached, _speech, _verified_archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--both-debug', action='store_true', help='also prepare the longer dev-clean debug clip')
    args = parser.parse_args()
    if not Path(os.environ.get('WMK_DATA', '')).is_absolute():
        raise ValueError('set an absolute WMK_DATA before launch')
    rows = [r for r in read_json(ROOT / 'manifests/audio.json')['clips'] if r['split'] == 'debug']
    ids = ['174-84280-0009', '1673-143396-0006']
    if not args.both_debug:
        rows, ids = rows[:1], ids[:1]
    if [r['id'] for r in rows] != ids or any(
            r['source'] != 'dev-clean' or r['file'] != f"audio/{r['id']}.flac" for r in rows):
        raise ValueError('unexpected debug fixture')
    missing = [r for r in rows if not _cached(DATA, r)]
    if missing:
        selection = [(r['id'], 'debug') for r in missing]
        with _verified_archive('dev-clean', None) as stream:
            for row, (actual, payload) in zip(missing, _speech(stream, 'dev-clean', selection), strict=True):
                if actual != row:
                    raise ValueError('debug fixture differs from manifests/audio.json')
                path = DATA / row['file']
                path.parent.mkdir(parents=True, exist_ok=True)
                with path.open('xb') as f:
                    f.write(payload)
                _cached(DATA, row)
    for row in rows:
        print('verified', DATA / row['file'], row['sha256'])


if __name__ == '__main__':
    main()
