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
