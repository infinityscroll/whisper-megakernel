"""Opt-in only: actual captured cooperative launches on the loaded CUDA extension."""
import pytest
import torch

from wmk.environment import configure
from wmk.oracle import tiny
from wmk.runtime import Shape, State, Weights
from wmk.schedules import MODES, Slot


def bits(x, y):
    assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))


@pytest.mark.parametrize('observe', [True, False])
@torch.inference_mode()
def test_advancing_graph_reuse_on_changed_tokens_and_caches(observe):
    configure()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fixture = dict(layers=32, capacity=448)
        params, own, cross, token = tiny(**fixture)
        _, own_b, cross_b, other = tiny(**fixture, seed=57)
        shape = Shape(32, 64, 4, 448, 13, 131)
        weights = Weights({k: torch.tensor(v, device='cuda') for k, v in params.items()}, shape)

        def source(a, b, p):
            return State(weights, torch.tensor(a, device='cuda'), torch.tensor(b, device='cuda'), p)

        a, b = source(own, cross, 4), source(own_b, cross_b, 4)
        boundary = source(own_b, cross_b, 447)
        slot = Slot(weights, observe=observe)
        info = slot.capture([4, 5, 6, 447])
        assert info['nodes_by_position'] == {4: 32, 5: 32, 6: 32, 447: 32}
        assert slot.state.position == 4
        with pytest.raises(ValueError, match='aliased'):
            slot.restore(slot.state, token=token)
        with pytest.raises(ValueError, match='invalid'):
            slot.restore(a, token=shape.vocab)
        last_a = None
        for seed, first in ((a, token), (b, other), (a, token), (boundary, 130)):
            reference = []
            for mode in MODES:
                slot.restore(seed, token=first, poison=True)
                for i in range(1 if seed is boundary else 3):
                    p = seed.position + i
                    slot.token.fill_((first + 7*i) % shape.vocab)
                    slot.raw.fill_(torch.nan)
                    before = slot.state.self_kv.clone()
                    slot.invoke(mode, p)
                    assert slot.state.position == p+1 and not slot.state.first_layer
                    assert slot.raw.isfinite().all()
                    bits(slot.state.native_cross, seed.native_cross)
                    bits(slot.state.self_kv[:, :, :p], before[:, :, :p])
                    bits(slot.state.self_kv[:, :, p+1:], before[:, :, p+1:])
                    values = [slot.raw, slot.state.self_kv[:, 0, p], slot.state.self_kv[:, 1, p], slot.workspace.hidden]
                    if observe:
                        values.append(slot.workspace.capture)
                    if mode == 'full':
                        reference.append([x.clone() for x in values])
                    else:
                        for value, expected in zip(values, reference[i], strict=True):
                            assert value.isfinite().all()
                            bits(value, expected)
                    slot.check_guards()
                with pytest.raises(ValueError):
                    slot.invoke(mode, p)  # stale position
            if seed is a:
                if last_a is not None:
                    bits(slot.raw, last_a)
                last_a = slot.raw.clone()
            if seed is b:
                assert not torch.equal(slot.raw, last_a)
        assert slot.replays == {4: 3, 5: 3, 6: 3, 447: 1}
        with pytest.raises(ValueError):
            slot.invoke('graph32', 448)
        side.synchronize()
    with pytest.raises(RuntimeError, match='stream'):
        slot.restore(a, token=token)
    with torch.cuda.stream(side):
        slot.raw = torch.empty_like(slot.raw)
        with pytest.raises(RuntimeError, match='storage'):
            slot.restore(a, token=token)
