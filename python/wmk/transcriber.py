"""Resident English large-v3 client. Importing this module does not load CUDA."""
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns
import warnings

import numpy as np

from .audio import load_pcm
from .contract import Decisions, ROOT, SPEC, check_audio, read_json

_TOKENS = read_json(ROOT / 'manifests/tokens.json')


@dataclass(frozen=True)
class TranscriptionResult:
    """One completed window. Decisions include EOT; the last ID is never fed back."""

    text: str
    stop_reason: str
    decisions: int
    steps: int
    cap: int
    truncated: bool
    selected_ids: tuple[int, ...]
    prompt: tuple[int, ...]
    backend: str
    mode: str
    timings_ms: dict[str, float]
    phases: list[dict]
    frontend: str = 'eager'

    @classmethod
    def from_log(cls, row, *, backend, timings_ms):
        """Check the full decoder log, including EOT precedence at the cap."""
        log = Decisions(_TOKENS['eot'])
        for token in row['selected_ids']:
            log.select(token)
        captured = row['mode'] == 'graph32' and row.get('frontend') == 'graph' and backend == 'openai'
        if ((row['mode'] != 'full' and not captured) or row['prompt'] != _TOKENS['prompt']
                or row['scalar_stop_checks'] != len(log.selected_ids)
                or any(row[k] != v for k, v in log.log().items())):
            raise ValueError('inconsistent decoder prompt, mode or termination log')
        return cls(text=row['text'], stop_reason=row['stop_reason'], decisions=row['decisions'],
                   steps=row['steps'], cap=log.limit, truncated=log.stop_reason == 'length',
                   selected_ids=tuple(log.selected_ids), prompt=tuple(row['prompt']),
                   backend=backend, mode=row['mode'], timings_ms=timings_ms,
                   phases=row.get('phases', []), frontend=row.get('frontend', 'eager'))


def _open(encoder, *, frontend='eager', decoder='full'):
    # Keep optional model and CUDA imports out of discovery and CPU tests.
    import torch
    from .inference import Phases, Pipeline, mark, mel_for_pcm
    from .models import load_faster, load_openai

    with torch.inference_mode():
        if encoder == 'faster-whisper':
            from .ct2 import FromFeatures, encode_pcm

            pipeline = FromFeatures(load_openai())
            faster = load_faster()
        elif frontend == 'graph':
            from .graph_front import GraphFront
            pipeline = GraphFront(load_openai(), decoder=decoder)
        else:
            class FromPCM(Pipeline):
                def _features(self, audio, phases):
                    with mark('audio', phases=phases):
                        if frontend == 'short':
                            from .short_mel import segment
                            mel = segment(audio).to('cuda').to(torch.float16)
                        else:
                            mel = mel_for_pcm(audio)
                    with mark('encoder', phases=phases):
                        return self.model.encoder(mel[None])

            pipeline = FromPCM(load_openai())
        # Complete repacking before handing the client to another worker thread.
        torch.cuda.synchronize()

    @torch.inference_mode()
    def decode(audio, *, profile=False):
        phases = Phases() if profile else None
        # Keep CT2's StorageView alive until the synchronous final stop check.
        source = encode_pcm(faster, audio, phases=phases) if encoder == 'faster-whisper' else audio
        try:
            row = pipeline.transcribe(source, mode=decoder, phases=phases)
        except BaseException:
            if encoder == 'faster-whisper':
                # Without the final scalar read, PyTorch may still be reading
                # CT2-owned memory when the StorageView goes out of scope.
                torch.cuda.synchronize()
            raise
        if phases is not None:
            row['phases'] = phases.report()
        row['frontend'] = frontend
        return row

    decode.graph_info = getattr(pipeline, 'diagnostics', None)
    return decode


def _check_pcm(samples, sample_rate):
    if (sample_rate != 16000 or not isinstance(samples, np.ndarray)
            or samples.dtype != np.float32 or samples.ndim != 1):
        raise ValueError('expected mono float32 NumPy samples at 16000 Hz')
    check_audio(samples.size)
    if not np.isfinite(samples).all():
        raise ValueError('audio contains nonfinite samples')


class Transcriber:
    """Load once per worker. Calls are serialized because the model uses KV hooks."""

    def __init__(self, *, encoder='openai', frontend='eager', decoder='full'):
        if encoder not in ('openai', 'faster-whisper'):
            raise ValueError('encoder must be openai or faster-whisper')
        if frontend not in ('eager', 'short', 'graph') or (frontend != 'eager' and encoder != 'openai'):
            raise ValueError('frontend must be eager, or short/graph with the OpenAI encoder')
        if decoder not in ('full', 'graph32') or (decoder == 'graph32' and frontend != 'graph'):
            raise ValueError('decoder must be full, or graph32 with the graph frontend')
        self.frontend, self.decoder = frontend, decoder
        self._lock = Lock()
        self._encoder = encoder
        self._decode = _open(encoder) if frontend == 'eager' else _open(encoder, frontend=frontend, decoder=decoder)

    @property
    def graph_info(self):
        from copy import deepcopy
        with self._lock:
            return deepcopy(getattr(self._decode, 'graph_info', None))

    def _run(self, samples, sample_rate, *, profile=False, file_start=None):
        start = perf_counter_ns()
        _check_pcm(samples, sample_rate)
        pcm = np.require(samples, requirements=['C', 'A', 'W'])
        queued = perf_counter_ns()
        with self._lock:
            acquired = perf_counter_ns()
            row = self._decode(pcm, profile=True) if profile else self._decode(pcm)
            done = perf_counter_ns()
        begin = start if file_start is None else file_start
        return row, dict(file_read=(start-begin)/1e6, input=(queued-start)/1e6,
                         lock_wait=(acquired-queued)/1e6, decode=(done-acquired)/1e6,
                         total=(done-begin)/1e6)

    def transcribe(self, samples, *, sample_rate=16000) -> str:
        """Transcribe one nonempty mono float32 NumPy buffer of at most 30 s."""
        row, _ = self._run(samples, sample_rate)
        if isinstance(row, str):  # legacy text-only device adapters
            return row
        if row['stop_reason'] == 'length':
            warnings.warn(f"transcript truncated at {SPEC['max_decisions']} decisions; "
                          'use transcribe_result to inspect termination', RuntimeWarning, stacklevel=2)
        return row['text']

    def transcribe_file(self, path) -> str:
        """Read a local file with the same 16 kHz resampler as the file study."""
        return self.transcribe(load_pcm(path))

    def transcribe_result(self, samples, *, sample_rate=16000, profile=False) -> TranscriptionResult:
        """As transcribe(), with IDs, termination and optional instrumented phases."""
        row, times = self._run(samples, sample_rate, profile=profile)
        return TranscriptionResult.from_log(row, backend=self._encoder, timings_ms=times)

    def transcribe_file_result(self, path, *, profile=False) -> TranscriptionResult:
        """As transcribe_file(), including the file reader in client time."""
        start = perf_counter_ns()
        row, times = self._run(load_pcm(path), 16000, profile=profile, file_start=start)
        return TranscriptionResult.from_log(row, backend=self._encoder, timings_ms=times)
