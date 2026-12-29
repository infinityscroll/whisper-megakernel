"""CPU-only invariants. No models, fixture files or timing thresholds."""
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from experiments.mel_exact import frontend
from experiments.mel_exact.probe import original
from wmk.short_mel import HOP, TAIL, WINDOW, dimensions


@pytest.fixture(scope='module', autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def same_bits(a, b):
    assert torch.equal(a.view(torch.int32), b.view(torch.int32))
    assert torch.equal(a.half().view(torch.int16), b.half().view(torch.int16))


def test_geometry_including_a_wholly_silent_unreflected_frame():
    for n in range(1, 480001):
        kept, total = dimensions(n)
        assert kept == n // 160 and total == kept + 56
        center = (kept + 3) * HOP
        assert kept + 3 < total
        assert n <= center - WINDOW // 2 and center + WINDOW // 2 <= n + TAIL


@pytest.mark.parametrize('n', [1, 159, 160, 161, 199, 200, 201, 319, 320, 497, 479999, 480000])
def test_reflection_and_power_are_bit_exact(n):
    x = np.random.default_rng(n).standard_normal(n, dtype=np.float32)
    x[::7] = -0.0
    padded = F.pad(torch.from_numpy(x), (0, TAIL))
    ref = F.pad(padded[None], (200, 200), mode='reflect')[0]
    assert torch.equal(frontend._center(x).view(torch.int32), ref.view(torch.int32))
    z = torch.stft(padded, 400, 160, window=torch.hann_window(400), return_complex=True)
    power = z[:, :-1].abs() ** 2
    assert torch.equal(frontend._power(x).view(torch.int32), power.view(torch.int32))


def test_discarded_peak_controls_all_retained_frames():
    x = np.zeros(1599, np.float32)
    silence = frontend.segment(x)
    x[-1] = 1  # Past the support of frame 8, but not of discarded frames.
    got = frontend.segment(x)
    same_bits(got, original(x))
    assert torch.all(got[:, :9] > silence[:, :9])
    assert not torch.count_nonzero(got[:, 9:].view(torch.int32))  # +0, not -0


def test_strides_readonly_and_independent_lifetimes():
    source = np.random.default_rng(42).standard_normal(8003, dtype=np.float32)
    initial = source.copy()
    for view in (source[1::3], source[::-2], np.broadcast_to(source[:1], (1000,))):
        view.flags.writeable = False
        same_bits(frontend.segment(view), original(view.copy()))
    np.testing.assert_array_equal(source, initial)
    a = frontend.segment(source)
    saved = a.clone()
    source[:] = -0.0
    b = frontend.segment(source)
    assert a.is_contiguous() and b.is_contiguous() and a.data_ptr() != b.data_ptr()
    same_bits(a, saved)
    assert not torch.equal(a, b)
    b.fill_(123.)
    same_bits(frontend.segment(source), original(source))
    same_bits(a, saved)


@pytest.mark.parametrize('bad', [[], np.zeros(0, np.float32), np.zeros(480001, np.float32),
                                 np.zeros(1, np.int16), np.zeros(1, np.float64),
                                 np.zeros((1, 160), np.float32), np.array(1., np.float32),
                                 *(np.array([v], np.float32) for v in (np.nan, np.inf, -np.inf)),
                                 np.full(400, np.finfo(np.float32).max, np.float32)])
def test_bad_pcm_fails_closed(bad):
    with pytest.raises(ValueError):
        frontend.segment(bad)


def test_bad_rate_and_autocast_fail_closed():
    x = np.zeros(160, np.float32)
    with pytest.raises(ValueError):
        frontend.segment(x, sample_rate=8000)
    with torch.autocast('cpu'), pytest.raises(RuntimeError, match='no CPU autocast'):
        frontend.segment(x)


@pytest.mark.parametrize('version', ['2.15.0', '2.15.1+cpu', '2.15.0+cu131'])
def test_reject_unqualified_torch_wheels(monkeypatch, version):
    frontend._window.cache_clear()
    monkeypatch.setattr(torch, '__version__', version)
    with pytest.raises(RuntimeError, match='unsupported CPU mel experiment versions'):
        frontend.segment(np.zeros(160, np.float32))


def test_gate_rejects_a_single_signed_zero_change(monkeypatch):
    from hashlib import sha256
    from experiments.mel_exact.probe import check

    segment = frontend.segment

    def wrong_sign(pcm):
        y = segment(pcm)
        y[0, -1] = -0.0
        return y

    monkeypatch.setattr(frontend, 'segment', wrong_sign)
    with pytest.raises(AssertionError, match='1 changed torch.float32'):
        check('negative-control', np.zeros(160, np.float32), {}, sha256())
