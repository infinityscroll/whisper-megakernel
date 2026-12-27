import numpy as np
import pytest

from wmk.contract import read_json, ROOT
from wmk.holdout import HOLDOUT, validate


def test_development_holdout_does_not_reuse_a_speaker():
    info=read_json(HOLDOUT)
    excluded={r['speaker'] for r in read_json(ROOT/'manifests/audio.json')['clips']}
    validate(info['clips'],excluded)
    assert info['seed']==20250625
    with pytest.raises(ValueError): validate(info['clips'],excluded|{info['clips'][0]['speaker']})


@pytest.mark.parametrize('width',[1280,5120])
def test_packed_128_is_a_permutation_preserving_each_lane_order(width):
    matrix=np.arange(3*width,dtype=np.uint16).reshape(3,width)
    packed=matrix.reshape(-1,4,32,2).transpose(0,2,1,3).copy().reshape(3,width)
    for r in range(3):
        for lane in range(32):
            original=matrix[r].reshape(-1,32,2)[:,lane,:]
            wide=packed[r].reshape(-1,32,4,2)[:,lane,:,:].reshape(-1,2)
            np.testing.assert_array_equal(original,wide)


def test_cross_values_permutation_is_lossless_and_preserves_each_group():
    x=np.arange(1500*1280,dtype=np.uint32).reshape(1500,1280)
    packed=x[:1472].reshape(23,8,8,1280).transpose(0,2,3,1).copy().reshape(-1,8)
    for col in [0,1,31,32,63,64,1279]:
        for group in range(8):
            chunks=packed[(np.arange(23)*8+group)*1280+col]
            restored=np.r_[chunks.ravel(),x[1472+group::8,col]]
            np.testing.assert_array_equal(restored,x[group::8,col])


def test_packed_cross_key_pairs_and_final_four_rows():
    x=np.arange(1500*1280,dtype=np.uint32).reshape(1500,20,2,32)
    packed=x.reshape(375,4,20,2,32).transpose(0,2,4,1,3).copy().reshape(-1,4,2)
    for head in [0,7,19]:
        for lane in [0,1,30,31]:
            blocks=packed[(np.arange(375)*20+head)*32+lane]
            np.testing.assert_array_equal(blocks.reshape(-1,2),x[:,head,:,lane])


def test_dynamic_input_packet_index_is_static_weight_permutation():
    x=np.arange(5120,dtype=np.int32)
    target=(x & ~255)+((x & 62)<<2)+((x>>5)&6)+(x&1)
    packed=x.reshape(-1,4,32,2).transpose(0,2,1,3).flatten()
    np.testing.assert_array_equal(packed[target],x)


def test_paired_down_warps_preserve_both_recurrences():
    j=np.arange(5120)
    slots=(j&1)*2560+(j//512)*256+((j>>1)&31)*8+((j>>6)&7)
    packed=j.reshape(10,8,32,2).transpose(3,0,2,1).copy()
    np.testing.assert_array_equal(packed.flatten()[slots],j)
    for lane in range(32):
        for side in range(2):
            np.testing.assert_array_equal(packed[side,:,lane].flatten(),j[2*lane+side::64])


def test_ordered_logical_traffic_changes_but_not_useful_bytes():
    from bench.traffic import traffic, render
    grid=512
    for p in (4,32,128,447):
        d=traffic(p,grid)
        assert d['useful']==traffic(p)['useful']
        assert d['cross_pack_bytes_per_file']==491520000
        assert d['score_rw']==32*20*(1500+p+1)*2*7
        assert d['affine']==(32*(480+160+grid)+grid)*1280*8
    assert 'per file' in render(1400,dict(name='test',grid=grid,local_norm=True,fused_probabilities=True))
