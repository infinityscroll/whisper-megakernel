"""Opt-in, CPU-only large-v3 frontend experiment. Run the local bit gate first."""
from functools import cache
import math
import sys

import numpy as np
import torch
from whisper import audio

from wmk.short_mel import HOP, TAIL, WINDOW, dimensions
from wmk.transcriber import _check_pcm


@cache
def _window():
    from whisper import __version__ as whisper_version

    if (sys.version_info[:2] != (3, 12) or np.__version__ != '2.2.6'
            or whisper_version != '20250625'
            or str(torch.__version__) not in ('2.15.0+cpu', '2.15.0+cu132')):
        raise RuntimeError('unsupported CPU mel experiment versions')
    if ((WINDOW, HOP, TAIL) != (400, 160, 8960)
            or (audio.N_FFT, audio.HOP_LENGTH, audio.N_FRAMES, audio.N_SAMPLES, audio.SAMPLE_RATE)
            != (WINDOW, HOP, 3000, 480000, 16000)):
        raise RuntimeError('unsupported short-mel geometry')
    return torch.hann_window(WINDOW, dtype=torch.float32, device='cpu')


def _center(pcm):
    # Combine zero extension and STFT reflect padding in one private buffer.
    # Even for n=1, reflect the *extended* signal (samples 200 down to 1).
    # The final 200 reflected samples are entirely within the zero tail.
    half = WINDOW // 2
    end = half + len(pcm)
    x = np.empty(len(pcm) + TAIL + WINDOW, dtype=np.float32)
    x[half:end] = pcm
    x[end:] = 0.0
    x[:half] = x[2 * half:half:-1]
    return torch.from_numpy(x)


def _power(pcm):
    z = torch.stft(_center(pcm), WINDOW, HOP, window=_window(), center=False,
                   return_complex=True).t()[:-1]
    # Contiguous planes let vector hypot process one copy of each magnitude.
    # Preserve the FP32 rounding of |z| BEFORE squaring. Do not use re²+im².
    real, imag = z.real.contiguous(), z.imag.contiguous()
    return real.hypot_(imag).square_().t()


def segment(pcm, *, sample_rate=16000):
    """Return a new 128 x 3000 CPU float32 tensor; no request storage survives."""
    _check_pcm(pcm, sample_rate)
    if (torch.get_num_threads() != 1 or torch.get_default_dtype() != torch.float32
            or torch.is_autocast_enabled('cpu')):
        raise RuntimeError('requires one torch thread, float32 defaults and no CPU autocast')
    content, total = dimensions(len(pcm))
    power = _power(pcm)
    if power.shape != (WINDOW // 2 + 1, total):
        raise RuntimeError('unexpected short-tail STFT shape')
    mel = audio.mel_filters(power.device, 128) @ power
    mel.clamp_min_(1e-10).log10_()
    peak = mel.max()  # Includes all 56 tail hops, not just the encoder frames.
    if not math.isfinite(peak.item()):
        raise ValueError('nonfinite log-mel spectrum')
    torch.maximum(mel, peak - 8.0, out=mel)
    mel.add_(4.0).div_(4.0)

    # Write each region once, including positive zero in *mel* space. Do not
    # return a view into a larger allocation, even for the full 30 s window.
    result = mel.new_empty((128, 3000))
    result[:, :content].copy_(mel[:, :content])
    result[:, content:].zero_()
    return result
