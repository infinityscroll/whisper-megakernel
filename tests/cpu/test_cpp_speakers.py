from collections import Counter
from bench.cpp_speakers import schedule,NATIVE,WMK


def test_fixed_cohort_visit_order_and_warmups():
    labels = [str(k) for k in range(27)]
    rows = [q for i in (0,1) for q in schedule(labels,i,False)]
    assert len(rows)==648
    assert sum(q['stage']=='timed' for q in rows)==432
    for group in ('file','pcm'):
        for name in (NATIVE,WMK):
            for key in labels:
                visits = [q for q in rows if (q['scope'],q['mode'],q['clip_id'])==(group,name,key)]
                assert [q['rep'] for q in visits]==[-1,0,1,-1,0,1]
                assert Counter(q['order'] for q in visits if q['stage']=='timed')=={0:2,1:2}
                assert Counter(q['predecessor'] for q in visits if q['stage']=='timed')=={NATIVE:2,WMK:2}


def test_shared_pcm_digest_must_match_and_may_be_echoed():
    import pytest
    from bench.cpp_speakers import record
    q=dict(mode=WMK,scope='pcm')
    response=dict(mode=WMK,pcm_sha256='input',output=dict(text='Test'))
    row=record(q,response,{'pcm_sha256':'input'},None,None,'Reference',str.lower)
    assert row['pcm_sha256']=='input' and row['normalized_text']=='test'
    with pytest.raises(ValueError):
        record(q,response,{'pcm_sha256':'wrong'},None,None,'Reference',str.lower)
