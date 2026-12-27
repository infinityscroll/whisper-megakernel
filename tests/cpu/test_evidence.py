"""Review checked-in evidence when present. No accelerator or recording is needed."""
import math
import pytest
from wmk.contract import ROOT, read_json, sha, SPEC


def test_frozen_gate_is_derived_from_teacher_alone():
    g=read_json(ROOT/'tests/tolerances.json')['real']
    assert g['kv_max_abs']==g['hidden_max_abs']==0.02 and g['logits_max_abs']==0.078125
    f=ROOT/'results/development/calibration.json'
    if not f.exists(): pytest.skip('source-only GPU staging bundle')
    d=read_json(f)
    assert sha(f)==g['calibration_sha256'] and d['split']=='calibration'
    assert [r['p'] for r in d['measurements']]==SPEC['positions']
    assert max(4,math.floor(128*max(r['raw']['max_abs'] for r in d['measurements']))+1)/64==g['logits_max_abs']


def test_checked_in_development_proofs_are_not_desktop_results():
    from bench.development import dev_report
    primary=ROOT/'results/development'
    if not (primary/'fusion').is_dir(): pytest.skip('source-only GPU staging bundle')
    assert read_json(primary/'failed/w128-chain.json')['status']=='FAIL'
    for folder in (primary, ROOT/'results/selected'):
        if not (folder/'fusion').exists(): continue
        text=dev_report(folder)
        assert 'Development only' in text and 'UNVERIFIED' in text
        log=read_json(folder/'demo.json')
        assert log['device']!=SPEC['device'] and log['role']=='development'
        for mode,n in [('full',1),('layerwise',32)]:
            t=read_json(folder/f'trace-{mode}.json')
            assert t['log_sha256']==sha(folder/'traces'/f'{mode}.json')
            assert t['scope']=='transcription' and t['steps']==log['decisions']-1
            assert t['kernels']==n*t['steps']
            assert t['binary_sha256']==log['binary_sha256']
