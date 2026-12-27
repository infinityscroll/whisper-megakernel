"""One bounded, endpointed Whisper utterance. No VAD or rolling decode."""
from contextlib import contextmanager
from dataclasses import dataclass
from threading import Lock
from time import perf_counter_ns

import numpy as np

from .contract import SPEC
from .transcriber import Transcriber, TranscriptionResult, _check_pcm


@dataclass(frozen=True)
class EndpointResult:
    result: TranscriptionResult
    samples: int
    speech_end_ns: int | None
    endpoint_ns: int
    final_ns: int

    @property
    def endpoint_wait_ms(self) -> float | None:
        if self.speech_end_ns is not None:
            return (self.endpoint_ns - self.speech_end_ns) / 1e6

    @property
    def endpoint_to_final_ms(self) -> float:
        return (self.final_ns - self.endpoint_ns) / 1e6

    @property
    def speech_end_to_final_ms(self) -> float | None:
        if self.speech_end_ns is not None:
            return (self.final_ns - self.speech_end_ns) / 1e6


class EndpointSession:
    """Caller owns turn boundaries. Share a resident engine, not a session.

    Audio is copied on acceptance. Only finish or a confirmed pause runs the
    model, synchronously, once. No idle timeout: a late packet isn't silence.
    """

    def __init__(self, engine: Transcriber):
        self._engine = engine
        self._pcm = np.empty(SPEC['max_samples_16khz'], np.float32)
        self._lock = Lock()
        self._count = 0
        self._state = 'open'
        self._final = None

    @contextmanager
    def _exclusive(self):
        if not self._lock.acquire(blocking=False):
            raise RuntimeError('session busy; serialize operations on one utterance')
        try:
            if self._state == 'closed':
                raise RuntimeError('session closed')
            yield
        finally:
            self._lock.release()

    def _require_open(self):
        if self._state != 'open':
            raise RuntimeError(f'session {self._state}; reset before the next utterance')

    def accept_audio(self, samples, *, sample_rate=16000) -> None:
        """Copy one nonempty mono float32 chunk; never decode a prefix on overflow."""
        with self._exclusive():
            self._require_open()
            if isinstance(samples, np.ndarray) and samples.size > self._pcm.size - self._count:
                self._state = 'overflow'
                raise ValueError('utterance exceeds 30 seconds; reset and explicitly segment upstream')
            _check_pcm(samples, sample_rate)
            end = self._count + samples.size
            self._pcm[self._count:end] = samples
            self._count = end

    def finish(self, *, speech_end_ns: int | None = None) -> EndpointResult:
        """Explicit endpoint. Use the source's perf_counter_ns speech-end time, if known."""
        return self._finish(speech_end_ns, None, 0)

    def finish_on_pause(self, *, speech_end_sample: int, speech_end_ns: int | None = None,
                        pause_ms: int = 350) -> EndpointResult | None:
        """Finish only after enough *sampled* quiet following a caller's speech marker.

        speech_end_sample is the exclusive end offset in this utterance. Update
        it if speech resumes. Nothing is trimmed, even in the final packet.
        """
        if type(speech_end_sample) is not int or speech_end_sample <= 0:
            raise ValueError('expected a positive speech-end sample offset')
        if type(pause_ms) is not int or not 0 < pause_ms < 30000:
            raise ValueError('expected a pause of 1 to 29999 ms')
        return self._finish(speech_end_ns, speech_end_sample, pause_ms)

    def _finish(self, speech_end_ns, speech_end_sample, pause_ms):
        endpoint_ns = perf_counter_ns()
        with self._exclusive():
            if self._state == 'finished':
                return self._final
            self._require_open()
            if not self._count:
                raise ValueError('cannot finish an empty utterance')
            if speech_end_ns is not None and (type(speech_end_ns) is not int
                                              or not 0 <= speech_end_ns <= endpoint_ns):
                raise ValueError('expected a past speech end in the perf_counter_ns clock')
            if speech_end_sample is not None:
                if speech_end_sample > self._count:
                    raise ValueError('speech end is beyond the buffered audio')
                if self._count - speech_end_sample < pause_ms * 16:
                    return None
            try:
                result = self._engine.transcribe_result(self._pcm[:self._count])
            except BaseException:
                self._state = 'failed'  # no hidden retry on a repeated finish
                raise
            self._final = EndpointResult(result, self._count, speech_end_ns, endpoint_ns, perf_counter_ns())
            self._state = 'finished'
            return self._final

    def cancel(self) -> None:
        """Discard an unfinished turn; an in-flight synchronous decode is not interruptible."""
        with self._exclusive():
            if self._state == 'finished':
                raise RuntimeError('utterance already finished')
            self._count = 0
            self._state = 'cancelled'

    def reset(self) -> None:
        """Discard the current turn, keeping the buffer and resident engine for the next."""
        with self._exclusive():
            self._count = 0
            self._final = None
            self._state = 'open'

    def close(self) -> None:
        """Release this session's resources, not the shared model."""
        if self._state != 'closed':
            with self._exclusive():
                self._pcm = self._engine = self._final = None
                self._count = 0
                self._state = 'closed'
