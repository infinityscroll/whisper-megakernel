"""Archive-only CPU checks. Source-only distributions may omit the live board."""
import json

import pytest

from tools.verify_heldout import BOARD, check_workers, verify
from bench.client_corpus import check_frozen
from bench.cpp_speakers import audit
from wmk.contract import read_json

pytestmark = pytest.mark.skipif(not BOARD.exists(), reason='source-only distribution')


def test_pro_crossover_replay():
    summary = verify()
    for scope in ('file', 'pcm'):
        result = summary[scope]
        assert result['primary'] is False and result['wer_qualified'] is False
        assert len({r['speaker'] for r in result['paired']}) == 27
        for mode, edits in [('wmk-openai', 58), ('whisper.cpp', 57)]:
            metrics = result['metrics'][mode]
            assert (metrics['timed_requests'], metrics['errors'], metrics['words']) == (108, edits, 945)
            assert metrics['observed_truncated_clips'] == 0


@pytest.mark.parametrize('change', ['launch', 'binary', 'flash'])
def test_wrong_worker_rejected(change):
    workers = read_json(BOARD / 'independent/evidence.json')['workers']
    live = read_json(BOARD / 'short-study/qualification.json')['live']
    if change == 'launch':
        workers[2], workers[3] = workers[3], workers[2]
    elif change == 'binary':
        workers[1]['build']['binary_sha256'] = '0' * 64
    else:
        workers[3]['flash_attn'] = False
    with pytest.raises(ValueError, match='launch|worker'):
        check_workers(workers, live)


def test_wrong_predecessor_rejected(tmp_path):
    primary = BOARD / 'short-study'
    clips = check_frozen(primary, read_json(primary / 'qualification.json'))
    with (BOARD / 'independent/0.jsonl').open() as data:
        first = json.loads(next(data))
    first['predecessor'] = first['mode']  # First request of the fresh pair has no predecessor.
    (tmp_path / '0.jsonl').write_text(json.dumps(first) + '\n')
    with pytest.raises(ValueError, match='incorrect request'):
        audit(tmp_path, clips, 'short', smoke=False)
