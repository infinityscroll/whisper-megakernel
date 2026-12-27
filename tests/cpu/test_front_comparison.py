import pytest
from bench.front_comparison import PAIRS, plan, measure


def samples(changes):
    names, labels = ('plain','prefill'), ['first', 'second']
    rows=[]
    for q in plan(names, labels, PAIRS):
        wall=100 if q['mode']=='plain' else changes.get((q['boundary'],q['label']),95)
        rows.append(dict(request=q,wall_ms=wall,telemetry=dict(used_mib=7000),
                         transcript=dict(stop='eot',text=q['label'])))
    return rows,names,labels


def test_pair_promotion_requires_consistency_and_nonregression():
    assert measure(*samples({}))['selected']=='prefill'
    assert measure(*samples({('file','first'):102}))['selected']=='plain'
    assert measure(*samples({('pcm','first'):111}))['selected']=='plain'
    rows,a,b=samples({})
    for clip in b:
        for scope in ('file','pcm'):
            assert sum(r['request']['order'] for r in rows if r['request']['mode']==a[0] and
                       r['request']['boundary']==scope and r['request']['label']==clip)==PAIRS//2


def test_no_dropped_or_changed_pair():
    rows,a,b=samples({})
    with pytest.raises(ValueError):
        measure(rows[:-1],a,b)
    rows[-1]['transcript']['text']='oops'
    with pytest.raises(ValueError):
        measure(rows,a,b)
