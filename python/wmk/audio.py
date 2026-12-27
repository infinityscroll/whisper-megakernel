"""One-window file reader using FFmpeg libraries in-process, not a subprocess."""
from pathlib import Path

import numpy as np

from .contract import check_audio


def load_pcm(path):
    import av
    # The file is opened afresh every time. Retain the same s16 -> float32
    # conversion as OpenAI's CLI-based loader. No caching or silent trimming.
    samples = []
    total = 0
    with av.open(str(Path(path)), mode='r') as src:
        if not src.streams.audio:
            raise ValueError('missing audio stream')
        converter = av.AudioResampler(format='s16', layout='mono', rate=16000)
        for frame in src.decode(audio=0):
            for mono in converter.resample(frame):
                total += mono.samples
                check_audio(total)
                samples.append(mono.to_ndarray().reshape(-1))
        for mono in converter.resample(None):
            total += mono.samples
            check_audio(total)
            samples.append(mono.to_ndarray().reshape(-1))
    check_audio(total)
    result = np.concatenate(samples).astype(np.float32)
    if len(result) != total:
        raise ValueError('unexpected PCM layout')
    result *= 1.0 / 32768.0
    return result
