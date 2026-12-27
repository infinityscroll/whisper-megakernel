"""Runs only via the explicit GPU command. Missing CUDA or binary is a failure."""
import numpy as np
import pytest
import torch

from wmk.contract import ROOT, read_json
from wmk.environment import configure
from wmk.oracle import rounded, tiny
from wmk.runtime import Shape, State, Weights, Workspace, _control, step


@pytest.fixture(scope='session', autouse=True)
def target():
    configure()


def case(**kwargs):
    w, own, cross, token = tiny(**kwargs)
    l, _, c, width = own.shape
    shape = Shape(l, width, kwargs.get('heads',4), c, cross.shape[2], len(w['token_embedding.weight']))
    weights = Weights({k:torch.tensor(v,device='cuda') for k,v in w.items()},shape)
    t = torch.tensor([int(token)], dtype=torch.long, device='cuda')
    return shape, weights, t, (w, own, cross, token)


def guarded(shape, dtype, guards):
    n = int(np.prod(shape))
    base = torch.full((n+128,), -13, device='cuda', dtype=dtype)
    guards.extend([base[:64],base[-64:]])
    return base[64:-64].view(*shape)


@pytest.mark.parametrize('layers,heads,vocab,p',[(1,4,131,4),(2,4,131,47),(2,1,51866,12)])
@torch.inference_mode()
def test_oracle_and_ranges(layers,heads,vocab,p):
    s, weights, t, fixture = case(layers=layers,heads=heads,vocab=vocab,p=p)
    logits, kv, hidden = rounded(*fixture,p,heads)
    _, own, cross, _ = fixture
    tol = read_json(ROOT / 'tests/tolerances.json')['toy']
    guards = []
    answers = []
    for mode in ['full','layerwise','split','full']:
        a = guarded(own.shape, torch.half, guards).copy_(torch.from_numpy(own))
        b = guarded(cross.shape, torch.half, guards).copy_(torch.from_numpy(cross))
        work = Workspace(guarded((s.width,),torch.half,guards),guarded((s.scratch,),torch.half,guards),
                         guarded((s.layers,s.width),torch.half,guards))
        out = guarded((vocab,),torch.float,guards)
        state = State(weights,a,b,p)
        if mode == 'split':
            for i in range(layers):
                state._range(t,p,work,out,first=i,count=1)
                assert state.position == p + int(i == layers-1)
        else:
            (step if mode=='full' else _control)(t,p,state,work,out)
        torch.cuda.synchronize()
        assert state.position == p+1
        assert torch.isfinite(out).all() and torch.equal(out, out.half().float())
        assert b.cpu().numpy().tobytes() == cross.tobytes()
        got = a.cpu().numpy()
        for sl in [slice(None,p),slice(p+1,None)]:
            assert got[:,:,sl].tobytes() == own[:,:,sl].tobytes()
        for value,expected,tol_key in [(got[:,:,p],kv[:,:,p],'kv'),(out.cpu().numpy(),logits,'logits'),
                                        (work.capture.cpu().numpy(),hidden,'hidden')]:
            np.testing.assert_allclose(value,expected,atol=tol[tol_key+'_max_abs'],rtol=0,equal_nan=False)
        answers.append((out.clone(),a.clone(),work.capture.clone()))
    for answer in answers[1:]:
        for x,y in zip(answer, answers[0]):
            assert torch.equal(x.view(torch.uint8), y.view(torch.uint8))
    assert all((g == -13).all() for g in guards)


@torch.inference_mode()
def test_invalid_or_out_of_order():
    s,w,t,(_,own,cross,_) = case()
    a, b = (torch.as_tensor(v,device='cuda') for v in (own,cross))
    req = State(w,a,b)
    ws = Workspace.allocate(s)
    out = torch.empty(s.vocab,device='cuda')
    for p in [3,5,448,-1,4.0]:
        with pytest.raises(ValueError): step(t,p,req,ws,out)
    for invalid in [out.half(),out[:-1],out.cpu(),torch.empty(2*s.vocab,device='cuda')[::2],
                    ws.scratch.view(torch.float32)[:s.vocab]]:
        with pytest.raises(ValueError): step(t,4,req,ws,invalid)
    for invalid in (t.cpu(),t.int(),t.expand(2)):
        with pytest.raises(ValueError): step(invalid,4,req,ws,out)
    ws.scratch = torch.empty(s.scratch+1,device='cuda',dtype=torch.half)[1:]
    with pytest.raises(ValueError): step(t,4,req,ws,out)
    ws = Workspace.allocate(s)
    step(t,4,req,ws,out)
    with pytest.raises(ValueError): step(t,4,req,ws,out)
    assert req.position==5
    req.position=448
    with pytest.raises(ValueError): step(t,448,req,ws,out)


@torch.inference_mode()
def test_independent_streams():
    s,w,t,(_,own,cross,_) = case(layers=2)
    streams = [torch.cuda.Stream(),torch.cuda.Stream()]
    tasks = []
    for i,stream in enumerate(streams):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            a,b = (torch.tensor(v,device='cuda') for v in (own,cross))
            args = (t+i,4,State(w,a,b),Workspace.allocate(s),torch.zeros(s.vocab,device='cuda'))
            if i: args[0].remainder_(s.vocab)
            step(*args)
            tasks.append((args,args[-1].clone()))
    torch.cuda.synchronize()
    for args, predicted in tasks:
        args[2].position=4
        step(*args)
        assert torch.equal(predicted,args[-1])
    assert not torch.equal(tasks[0][1],tasks[1][1])


@torch.inference_mode()
def test_production_extreme_ranges():
    """Run the real 1,280-wide specialized paths under sanitizer without a model.

    Coalesced down, packed temporal values and all vocabulary rows, including
    their tails, must hit the last row at p=447 without touching prior rows.
    The constant input makes the all-zero expected projection independent of
    layout; nontrivial arithmetic is checked by the real, separate replay gates.
    """
    from wmk.runtime import LARGE
    plan=Weights.plan_for(LARGE)
    at=plan.attributes()
    assert at['grid']==at['sm_count']*at['grid_factor']<=at['sm_count']*at['active_per_sm']
    def zero(*shape, dtype=torch.half):
        return torch.zeros(shape,device='cuda',dtype=dtype)
    l,w,_,c,n,v=LARGE
    params=(zero(v,w,dtype=torch.float), zero(c,w,dtype=torch.float),
            zero(6*l+2,w,dtype=torch.float), zero(l,14*w*w+10*w),zero(v,w))
    guards=[]
    own=guarded((l,2,c,w),torch.half,guards).fill_(1.)
    cross=guarded((l,2,n,w),torch.half,guards).fill_(0.)
    work=Workspace.allocate(LARGE)
    out=guarded((v,),torch.float,guards).fill_(torch.nan)
    token=torch.tensor([v-1],device='cuda',dtype=torch.long)
    for layer in (0,l-1):
        plan.step(params,own,cross,work.hidden,work.scratch,token,out,None,c-1,layer,1,False,False)
        if layer==0: assert out.isnan().all()
    assert not out.count_nonzero() and not work.hidden.count_nonzero()
    assert not cross.count_nonzero() and torch.all(own[:,:,:-1,:]==1)
    assert not own[[0,-1],:,-1].count_nonzero() and torch.all(own[1:-1,:,-1]==1)
    assert all((g==-13).all() for g in guards)
    if at['striped']:
        unaligned=zero(v*w+2)[2:].view(v,w)
        with pytest.raises(ValueError):
            plan.step((*params[:-1],unaligned),own,cross,work.hidden,work.scratch,token,out,
                      None,c-1,0,1,False,False)
