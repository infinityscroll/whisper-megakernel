"""Request-local CUDA state. Only test and benchmark code may split a range."""
from dataclasses import dataclass
from typing import NamedTuple

import torch
import _wmk


class Shape(NamedTuple):
    layers: int
    width: int
    heads: int
    capacity: int
    audio: int
    vocab: int

    @property
    def scratch(self):
        return 3*self.width + max(4*self.width, self.heads*max(self.capacity, self.audio))


LARGE = Shape(32, 1280, 20, 448, 1500, 51866)


def striped_row(x):
    """Store four sequential half2 loads of each warp lane adjacently, losslessly."""
    return x.view(-1,4,32,2).transpose(1,2).contiguous().view_as(x)


def pack(state, s, striped=False, paired_down=False):
    """Pack once, outside the request. Cross K/V matrices are prefill-only."""
    w = s.width
    mats = ('attn.query', 'attn.key', 'attn.value', 'attn.out', 'cross_attn.query',
            'cross_attn.out', 'mlp.0', 'mlp.2')
    weights = torch.empty((s.layers, 14*w*w + 10*w), dtype=torch.half, device='cuda')
    affine = []
    for i in range(s.layers):
        prefix = f'blocks.{i}.'
        for name in ('attn_ln', 'cross_attn_ln', 'mlp_ln'):
            affine.extend(state[prefix + name + tag] for tag in ('.weight', '.bias'))
        cursor = 0
        for tag in ('.weight', '.bias'):
            for name in mats:
                if (name,tag) == ('attn.key','.bias'):
                    continue
                x = state[prefix + name + tag].detach().flatten()
                if striped and w==1280 and tag=='.weight':
                    if paired_down and name=='mlp.2':
                        x=x.half().view(-1,10,8,32,2).permute(0,4,1,3,2).contiguous().view(-1)
                    else:
                        x = striped_row(x.half())
                weights[i, cursor:cursor+x.numel()].copy_(x)
                cursor += x.numel()
        if cursor != weights.size(1):
            raise ValueError('weight layout mismatch')
    affine.extend([state['ln.weight'], state['ln.bias']])
    embed = state['token_embedding.weight'].detach()
    return (embed, state['positional_embedding'].detach(), torch.stack(affine).detach(),
            weights, striped_row(embed.half()) if striped and w==1280 else embed.half())


class Weights:
    @staticmethod
    def plan_for(shape):
        return _wmk.Plan(*shape)

    def __init__(self, state_dict, shape=LARGE):
        self.shape = shape
        self.plan = self.plan_for(shape)
        attributes = self.plan.attributes()
        self.keys4 = attributes.get('keys4', False) and shape == LARGE
        self.values8 = attributes.get('values8', False) and shape == LARGE
        self.params = pack(state_dict, shape, attributes['striped'], attributes.get('paired_down',False))
        if attributes['clock_probe']:
            raise RuntimeError('a phase probe is not a valid inference binary')


@dataclass
class Workspace:
    hidden: torch.Tensor
    scratch: torch.Tensor
    capture: torch.Tensor | None

    @classmethod
    def allocate(cls, shape=LARGE, capture=False):
        def empty(*dims):
            return torch.empty(*dims, device='cuda', dtype=torch.half)
        return cls(empty(shape.width), empty(shape.scratch),
                   empty(shape.layers, shape.width) if capture else None)


def pack_values(cross,keys4=False):
    # Native shape is unchanged. A small row-major tail avoids padding the 1500 keys.
    native = torch.empty_like(cross)
    if keys4:
        chunks=cross[:,0].view(32,375,4,20,2,32)
        native[:,0].view(32,375,20,32,4,2).copy_(chunks.permute(0,1,3,5,2,4))
    else:
        native[:,0].copy_(cross[:,0])
    tiles=cross[:,1,:1472].view(32,23,8,8,1280)
    native[:,1,:1472].view(32,23,8,1280,8).copy_(tiles.permute(0,1,3,4,2))
    native[:,1,1472:].copy_(cross[:,1,1472:])
    return native


@dataclass
class State:
    weights: Weights
    self_kv: torch.Tensor
    cross_kv: torch.Tensor
    position: int = 4
    first_layer: int = 0

    def __post_init__(self):
        self.native_cross = pack_values(self.cross_kv,self.weights.keys4) if self.weights.values8 else self.cross_kv

    def _range(self, token, p, workspace, logits_out, *, first, count,
               layerwise=False, trace=False):
        s = self.weights.shape
        if (type(p) is not int or p != self.position or not 4 <= p < s.capacity
                or first != self.first_layer or not 0 < count <= s.layers - first):
            raise ValueError('out of order, invalid position or range')
        self.weights.plan.step(self.weights.params, self.self_kv, self.native_cross,
                               workspace.hidden, workspace.scratch, token, logits_out,
                               workspace.capture, p, first, count, layerwise, trace)
        self.first_layer = (first + count) % s.layers
        if self.first_layer == 0:
            self.position += 1


def step(token, p, state, workspace, logits_out, *, trace=False):
    """Exactly one direct cooperative launch. No allocation, reset or scalar read."""
    state._range(token, p, workspace, logits_out, first=0, count=state.weights.shape.layers,
                 trace=trace)
    return logits_out


def _control(token, p, state, workspace, logits_out, *, trace=False):
    state._range(token, p, workspace, logits_out, first=0, count=state.weights.shape.layers,
                 layerwise=True, trace=trace)
    return logits_out
