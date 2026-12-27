"""Scientific safeguards for the opt-in, device-specific benchmark."""
import copy
import json

import pytest

from bench.bridge_report import bridge_rows
from bench.compare_schedules import reduce_times, summarize
from bench.pro_report import load, report
from wmk.contract import ROOT, read_json, sha
from wmk.holdout import HOLDOUT


@pytest.fixture
def identity():
    return dict(device='NVIDIA RTX PRO 6000 Blackwell Server Edition', binary_sha256='1'*64,revision='a'*40)


def test_no_data_and_eligibility(tmp_path):
    assert 'Not run' in report(tmp_path)
    assert reduce_times([10]*4,[8,10,9,7])==pytest.approx((.15,0))
    with pytest.raises(ValueError): summarize({'status':'FAIL'})


def test_repeat_and_provenance_guards(tmp_path,identity):
    modes=['full','layerwise','faster-whisper']
    clips={'one':dict(sha256='f'*64,text='One',duration_s=2.5)}
    for repeat in (0,1):
        folder=tmp_path/f'pro-holdout-{repeat}'
        folder.mkdir()
        info=dict(**identity,validation={m:'PASS' for m in modes}, status='PASS',repeat=repeat,
                  matched=True,comparable=True,plan='pro-holdout',manifest_sha256=sha(HOLDOUT))
        (folder/'evidence.json').write_text(json.dumps(info))
        data=[]
        for rep in range(5):
            for i,mode in enumerate(modes):
                data.append(dict(**identity,repeat=repeat,mode=mode,clip_id='one',clip_sha256='f'*64,
                                 rep=rep,order=(i-rep)%len(modes),reference='One',normalized_reference='one',
                                 text='One',normalized_text='one',latency_ms=14+i+rep,duration_s=2.5,tokens=1,
                                 positions=[4],input_ids=[123],selected_ids=[123,50257],stop_reason='eot',
                                 scalar_stop_checks=2))
        path=folder/'timings.jsonl'
        path.write_text(''.join(json.dumps(r)+'\n' for r in data))
    records,_=load(tmp_path,'pro-holdout',clips,modes,identity)
    assert len(records['full']['one'])==10
    for k,v in [('repeat',0),('clip_sha256','g'*64),('order',200),('binary_sha256','0'*64),('error','failed')]:
        broken=copy.deepcopy(data)
        broken[0][k]=v
        path.write_text(''.join(json.dumps(r)+'\n' for r in broken))
        with pytest.raises(ValueError): load(tmp_path,'pro-holdout',clips,modes,identity)


def test_native_substitution_not_a_recipe_for_cherry_picking():
    path=ROOT/'results/optimization/bridge-private.json'
    if not path.is_file(): pytest.skip('source-only staging bundle')
    cases={r['id']:r for r in read_json(ROOT/'manifests/audio.json')['clips'] if r['split']=='debug'}
    data=read_json(path)
    assert len(bridge_rows(data,cases,10))==4
    sample=next(s for s in data['clip_results'][0]['samples'] if s['engine']=='ct2')
    sample['ids']=sample['ids'][:-1]
    with pytest.raises(ValueError,match='differs from stock'): bridge_rows(data,cases,10)


def test_optimized_debug_binary_and_probe_gates():
    root=ROOT/'results/optimized'
    if not (root/'environment.json').exists(): pytest.skip('source-only staging bundle')
    env=read_json(root/'environment.json')
    attr=env['hardware']
    assert env['role']=='development' and env['compute_capability']==[12,0]
    assert attr['grid']==attr['grid_factor']*attr['sm_count']<=attr['active_per_sm']*attr['sm_count']
    assert not attr['clock_probe'] and attr['binary_version']==120
    assert read_json(root/'trace-negative.json')['status']=='FAIL'
    assert read_json(root/'trace-positive.json')['scope']=='fixture'
    for mode,count in [('full',1),('layerwise',32)]:
        trace=read_json(root/f'trace-{mode}.json')
        log=read_json(root/'traces'/f'{mode}.json')
        assert trace['status']=='PASS' and trace['scope']=='transcription'
        assert trace['binary_sha256']==log['binary_sha256']==env['binary_sha256']
        assert trace['log_sha256']==sha(root/'traces'/f'{mode}.json')
        assert trace['kernels']==count*(len(log['selected_ids'])-1)
    assert read_json(root/'correctness.json')['status']=='PASS'


def test_measured_pro_pilot_and_distinct_comparison_boundaries():
    from bench.bridge_report import isolated_samples, shared_input, bridge_rows
    from bench.report import compare, pairs, corpus, firsts
    from wmk.contract import SPEC
    root=ROOT/'results/optimized'
    if not (root/'isolation.json').exists(): pytest.skip('source-only staging bundle')
    by_id={c['id']:c for c in read_json(HOLDOUT)['clips']}
    env=read_json(root/'environment.json')
    samples,_=load(root,'pro-holdout',by_id,SPEC['modes'],env)
    iso=isolated_samples(root,by_id,env)
    shared=shared_input(root/'pro-audio-0',by_id,env)
    bridge=bridge_rows(read_json(root/'bridge.json'),by_id,5)
    for a,b,n in [(samples['full'],samples['faster-whisper'],10),(iso['full'],iso['faster-whisper'],5),
                  (shared['full'],shared['faster-shared-audio'],5),(bridge['file','bridge'],bridge['file','ct2'],5),
                  (bridge['encoded','bridge'],bridge['encoded','ct2'],5)]:
        paired=pairs(a,b)
        assert len(paired)==32 and all(len(group)==n for group in paired)
        # Check data integrity, not the direction of a scientific result.
        assert corpus(list(firsts(a).values()))[1]==corpus(list(firsts(b).values()))[1]==735
        lo,hi=compare(paired,'latency_ms')[2]
        assert float('-inf')<lo<=hi<=1
    assert 'Desktop 5090: **UNVERIFIED**' in report(root)
