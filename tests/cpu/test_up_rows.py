"""Counterpart to the whole-warp MLP experiment. No device claims."""
from collections import Counter
import pytest


@pytest.mark.parametrize('grid', [1, 2, 29, 89, 170, 419, 564, 639, 640, 641, 1024])
def test_every_mlp_row_is_owned_once_and_the_norm_is_ready(grid):
    warps, count = grid*8, 4*1280
    owners = {}
    for block in range(grid):
        for lane in range(8):
            first = lane*grid+block if warps < count else block*8+lane
            for r in range(first,count,warps):
                assert r not in owners and block*8 < count
                owners[r] = block
    assert sorted(owners) == list(range(count))
    if warps < count:
        by_block = Counter(owners.values())
        assert max(by_block.values())-min(by_block.values()) <= 1
