"""Resident English large-v3 transcriber for applications, not a benchmark."""
from threading import Lock

import numpy as np

from .audio import load_pcm
from .contract import check_audio


def _open(encoder):
    # Keep optional model and CUDA imports out of discovery and CPU tests.
    import torch
    from .inference import Pipeline, mel_for_pcm
    from .models import load_faster, load_openai

    with torch.inference_mode():
        if encoder == 'faster-whisper':
            from .ct2 import FromFeatures, encode_pcm

            pipeline = FromFeatures(load_openai())
            faster = load_faster()

            def decode(audio):
                storage = encode_pcm(faster, audio)
                return pipeline.transcribe(storage, mode='full')['text']
        else:
            class FromPCM(Pipeline):
                def _features(self, audio, phases):
                    return self.model.encoder(mel_for_pcm(audio)[None])

            pipeline = FromPCM(load_openai())

            def decode(audio):
                return pipeline.transcribe(audio, mode='full')['text']

    return torch.inference_mode()(decode)


class Transcriber:
    """Load once per worker. Calls are serialized because the model uses KV hooks."""

    def __init__(self, *, encoder='openai'):
        if encoder not in ('openai', 'faster-whisper'):
            raise ValueError('encoder must be openai or faster-whisper')
        self._lock = Lock()
        self._decode = _open(encoder)

    def transcribe(self, samples, *, sample_rate=16000) -> str:
        """Transcribe one nonempty mono float32 NumPy buffer of at most 30 s."""
        if (sample_rate != 16000 or not isinstance(samples, np.ndarray)
                or samples.dtype != np.float32 or samples.ndim != 1):
            raise ValueError('expected mono float32 NumPy samples at 16000 Hz')
        check_audio(samples.size)
        if not np.isfinite(samples).all():
            raise ValueError('audio contains nonfinite samples')
        with self._lock:
            return self._decode(np.require(samples, requirements=['C', 'A', 'W']))

    def transcribe_file(self, path) -> str:
        """Read a local file with the same 16 kHz resampler as the file study."""
        return self.transcribe(load_pcm(path))
