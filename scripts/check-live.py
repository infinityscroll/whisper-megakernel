"""Verify the recorded bytes without loading an extension, weights or credentials."""
from hashlib import sha256
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]/'results/live'
for name in ('board-a','board-b'):
    folder = root/name
    checked = set()
    for index in sorted(folder.glob('*.json')):
        records = json.loads(index.read_bytes()).get('sha256')
        if not isinstance(records, dict):
            continue
        for key, expected in records.items():
            path = (folder/key).resolve()
            if folder not in path.parents or sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError(f'bad result: {name}/{key}')
            if key.endswith('.json'):
                json.loads(path.read_bytes())
            if key.endswith('.jsonl'):
                for line in path.read_bytes().splitlines():
                    json.loads(line)
            checked.add(key)
    if not checked:
        raise ValueError(f'no files in {name}')
    print(name, len(checked), 'verified; this checks archive integrity, not hardware')
