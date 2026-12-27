import pytest
from wmk.contract import role, SPEC, ROOT, read_json


def test_sku_boundary():
    assert role('NVIDIA GeForce RTX 5090',(12,0),1)=='release'
    assert role('NVIDIA RTX PRO 6000 Blackwell Server Edition',(12,0),1)=='development'
    for name in ('NVIDIA RTX 6000 Ada','NVIDIA GeForce RTX 5090 Laptop GPU','NVIDIA GeForce RTX 5090 D','NVIDIA B200'):
        with pytest.raises(ValueError): role(name,(12,0),1)
    with pytest.raises(ValueError): role(SPEC['device'],(10,0),1)
    with pytest.raises(ValueError): role(SPEC['device'],(12,0),2)
    assert read_json(ROOT/'manifests/gpu.json')['compiler_target']=='sm_120'
    assert '120-real' in (ROOT/'CMakeLists.txt').read_text()


@pytest.mark.parametrize('cols',[1,15,16,64,131,256,512,1280,5120])
@pytest.mark.parametrize('offset',[0,2,16,32])
def test_wide_design_coverage(cols,offset):
    # Arithmetic design check only. No such variant is enabled without measurement.
    spans=[]
    for base in range(0,cols,512):
        for lane in range(32):
            start=base+16*lane
            if start>=cols: continue
            end=min(start+16,cols)
            wide=(offset+start*2)%32==0 and end-start==16
            if wide: spans.append(range(start,start+16))
            else: spans.extend(range(i,i+1) for i in range(start,end))
    assert [i for part in spans for i in part]==list(range(cols))
    if cols==1280 and offset==0:
        assert sum(part.start>=1024 for part in spans)==16
