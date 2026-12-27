"""Use the public faster-whisper encoder without altering CTranslate2 itself."""

import torch
from faster_whisper.audio import pad_or_trim

from .inference import Pipeline, mark


class FromFeatures(Pipeline):
    def _features(self, storage, phases):
        # The StorageView stays alive for the entire synchronous decode. Never
        # turn an unsupported CPU view or a different precision into a copy.
        interface = getattr(storage, '__cuda_array_interface__', None)
        if not interface:
            raise RuntimeError('expected a CTranslate2 CUDA StorageView')
        features = torch.as_tensor(storage, device='cuda')
        if (features.shape != (1, 1500, 1280) or features.dtype != torch.float16
                or features.data_ptr() != interface['data'][0]):
            raise RuntimeError('expected a zero-copy FP16 CT2 view on this device')
        return features


def encode_pcm(model, audio, *, phases=None):
    # Mirror the non-batched, first-window slicing in faster-whisper 1.2.1.
    with mark('audio', phases=phases):
        features = model.feature_extractor(audio)
        length = min(model.feature_extractor.nb_max_frames, features.shape[-1] - 1)
        window = pad_or_trim(features[:, :length])
    # Diagnostic API span, not an event on CTranslate2's internal stream.
    with mark('encoder', phases=phases):
        return model.encode(window)
