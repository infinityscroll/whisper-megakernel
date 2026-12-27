import pytest
import numpy as np
from wmk.contract import Decisions, SPEC, read_json, ROOT, check_audio, ranges, resident_grid
from wmk.replay import Replays, error, compare
from wmk.options import DECODE, TRANSCRIBE, FASTER
from bench.traffic import traffic, render


def test_stops_without_synthetic_eot():
    a = Decisions(77)
    assert [a.select(t) for t in [1,2,77]] == [True,True,False]
    assert a.log()['steps'] == 2 and a.positions == [4,5] and a.input_ids == [1,2]
    b = Decisions(77,2)
    assert [b.select(t) for t in [1,2]] == [True,False]
    assert b.log()['steps'] == 1 and b.positions == [4] and b.stop_reason == 'length'
    assert b.selected_ids == [1,2]
    with pytest.raises(ValueError): b.select(77)
    c = Decisions(77)
    assert not c.select(77) and c.log()['steps'] == 0
    d = Decisions(77)
    for _ in range(224): d.select(17)
    assert d.log()['steps'] == 223 and d.positions[-1] == 226


def test_options_and_filter_contract():
    t = read_json(ROOT/'manifests/tokens.json')
    assert t['prompt'] == [50258,50259,50360,50364] and t['first_only'] == [220,50257]
    assert t['always'] == sorted(set(t['controls'] + t['non_speech'])) and len(t['always']) == 88
    assert not set(t['first_only']) & set(t['always']) and max(t['always']) < 50364
    assert FASTER['max_new_tokens'] is None and FASTER['beam_size'] == 1
    assert DECODE['beam_size'] is None and 'no_speech_threshold' not in DECODE
    assert TRANSCRIBE['logprob_threshold'] is FASTER['log_prob_threshold'] is None
    assert min(448//2,448-3) == SPEC['max_decisions'] == 224
    for n in [0,480001]:
        with pytest.raises(ValueError): check_audio(n)
    check_audio(480000)


def test_grid_schedule_and_tail():
    for mode in ('full','layerwise'):
        assert [i for a,n in ranges(mode) for i in range(a,a+n)] == list(range(32))
        assert len(ranges(mode)) == (1 if mode == 'full' else 32)
    assert resident_grid(142,2,142) == 142
    for n,b in [(0,1),(2,285),(1,0)]:
        with pytest.raises(ValueError): resident_grid(142,n,b)
    warps = 142*8
    for rows in (131,1280,3840,5120,51866,20*1500):
        assert sorted(r for i in range(warps) for r in range(i,rows,warps)) == list(range(rows))


def test_useful_bytes():
    for p in SPEC['positions']:
        d = traffic(p)
        assert d['weights'] == 1468006400 and d['cross'] == 245760000 and d['tied'] == 132776960
        assert d['useful'] == 1846543360 + 163840*p
    with pytest.raises(ValueError): traffic(448)
    assert 'not run' in render() and 'not run' not in render(750)


def test_replay_dedup_corruption_and_numeric_fail_closed(tmp_path):
    replay = Replays(tmp_path, 'tiny')
    x = np.ones((1,2,4,64), np.float16)
    replay.start({'test':True}, features=x, cross=x)
    v = dict(updated=x[:,:,0], hidden=x[:,0,0], raw=np.ones(131), selected=3, margin=1.1)
    replay.append(4,prefix=[1]*5, prior=x, forced=False, **v)
    assert 'cross' not in replay.read(4) and np.array_equal(replay.read('common')['cross'],x)
    g = dict(read_json(ROOT/'tests/tolerances.json')['real'],logits_max_abs=.2)
    assert not compare(v,v,g)['failed']
    assert compare(dict(v,raw=v['raw']+0.3, selected=4),v,g)['failed'] == ['raw','argmax']
    with pytest.raises(FloatingPointError): error([np.inf],[1])
    with pytest.raises(ValueError): replay.append(448,prefix=[1]*449,prior=x,forced=True,**v)
    (replay.path/'4.npz').write_bytes(b'bad')
    with pytest.raises(ValueError): replay.read(4)
