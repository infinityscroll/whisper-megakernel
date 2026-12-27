"""No device, model, PyAV or audio downloads. Device outputs here are synthetic."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from wmk import endpoint, transcriber
from wmk.contract import Decisions, ROOT, read_json
from wmk.endpoint import EndpointSession


TOKENS = read_json(ROOT / 'manifests/tokens.json')


def log(text='example', *, capped=False):
    decisions = Decisions(TOKENS['eot'])
    for token in ([492] * 224 if capped else [492, TOKENS['eot']]):
        decisions.select(token)
    return dict(**decisions.log(), text=text, scalar_stop_checks=len(decisions.selected_ids),
                mode='full', prompt=TOKENS['prompt'])


def client(monkeypatch, decode, encoder='openai'):
    monkeypatch.setattr(transcriber, '_open', lambda name: decode)
    return transcriber.Transcriber(encoder=encoder)


def test_packets_owned_pause_resumption_and_clock(monkeypatch):
    now = 1_000_000_000
    monkeypatch.setattr(endpoint, 'perf_counter_ns', lambda: now)
    seen = []

    def decode(pcm):
        nonlocal now
        seen.append(pcm.copy())
        now += 37_000_000
        return log()

    stream = EndpointSession(client(monkeypatch, decode))
    source = np.linspace(-1, 1, 63, dtype=np.float32)
    packet = source[::2]
    before = packet.copy()
    packet.setflags(write=False)
    stream.accept_audio(packet)
    source[:] = 0  # the capture device may reuse its buffer immediately
    now += 9_000_000_000  # delayed delivery isn't 9 s of silence
    stream.accept_audio(np.zeros(3000, np.float32))
    assert stream.finish_on_pause(speech_end_sample=32) is None
    stream.accept_audio(np.ones(3, np.float32))  # speech resumes: new end marker
    speech_end = now
    marker = 32 + 3000 + 3
    stream.accept_audio(np.zeros(5599, np.float32))
    assert stream.finish_on_pause(speech_end_sample=marker, speech_end_ns=speech_end) is None
    assert not seen  # no rolling preview, even after a pause
    now += 370_000_000
    stream.accept_audio(np.zeros(1, np.float32))
    done = stream.finish_on_pause(speech_end_sample=marker, speech_end_ns=speech_end)
    assert done is stream.finish() and done.samples == marker + 5600
    assert done.result.text == 'example' and len(seen) == 1
    np.testing.assert_array_equal(seen[0], np.r_[before, np.zeros(3000), np.ones(3), np.zeros(5600)])
    assert done.speech_end_ns == speech_end and done.final_ns == now
    assert done.endpoint_wait_ms == 370 and done.endpoint_to_final_ms == 37
    assert done.speech_end_to_final_ms == 407
    with pytest.raises(RuntimeError, match='finished'):
        stream.accept_audio(packet)


def test_zero_speech_explicit_end_cancel_failure_and_reset(monkeypatch):
    decode = Mock(side_effect=[log(''), RuntimeError('device failure'), log('new')])
    stream = EndpointSession(client(monkeypatch, decode))
    with pytest.raises(ValueError, match='empty'):
        stream.finish()
    stream.accept_audio(np.ones(123, np.float32))
    stream.cancel()
    stream.cancel()
    with pytest.raises(RuntimeError, match='cancelled'):
        stream.finish()
    decode.assert_not_called()
    stream.reset()
    stream.accept_audio(np.zeros(480000, np.float32))
    final = stream.finish()
    assert final.samples == 480000 and final.result.text == ''
    assert final.speech_end_to_final_ms is final.endpoint_wait_ms is None
    assert final.endpoint_to_final_ms >= 0 and stream.finish() is final
    stream.reset()
    stream.accept_audio(np.zeros(1, np.float32))
    with pytest.raises(RuntimeError, match='device failure'):
        stream.finish()
    with pytest.raises(RuntimeError, match='failed'):
        stream.finish()
    stream.reset()
    stream.accept_audio(np.zeros(2, np.float32))
    assert stream.finish().result.text == 'new' and decode.call_count == 3
    stream.close()
    stream.close()
    for operation in (stream.reset, stream.finish, stream.cancel):
        with pytest.raises(RuntimeError, match='closed'):
            operation()


def test_reject_overflow_including_cross_packet_without_returning_prefix():
    engine = Mock()
    stream = EndpointSession(engine)
    for prefix in (0, 479999):
        stream.reset()
        if prefix:
            stream.accept_audio(np.zeros(prefix, np.float32))
        with pytest.raises(ValueError, match='30 seconds'):
            stream.accept_audio(np.zeros(480001-prefix, np.float32))
        with pytest.raises(RuntimeError, match='overflow'):
            stream.finish()
    engine.transcribe_result.assert_not_called()


def test_invalid_packets_and_markers(monkeypatch):
    engine = Mock()
    stream = EndpointSession(engine)
    for invalid in (np.zeros(0, np.float32), np.zeros(8), np.zeros((1, 2), np.float32),
                    np.array([np.inf], np.float32), np.array([np.nan], np.float32), b'bytes'):
        with pytest.raises(ValueError):
            stream.accept_audio(invalid)
    with pytest.raises(ValueError):
        stream.accept_audio(np.zeros(2, np.float32), sample_rate=8000)
    stream.accept_audio(np.zeros(8, np.float32))
    monkeypatch.setattr(endpoint, 'perf_counter_ns', lambda: 50)
    for stamp in (-1, 1.5, True, 51):
        with pytest.raises(ValueError, match='perf_counter_ns'):
            stream.finish(speech_end_ns=stamp)
    for offset, pause_ms in ((9, 350), (0, 350), (1, 0), (1, 1.5)):
        with pytest.raises(ValueError):
            stream.finish_on_pause(speech_end_sample=offset, pause_ms=pause_ms)
    engine.transcribe_result.assert_not_called()


def test_interleaved_sessions_one_serialized_engine(monkeypatch):
    entered, release = Event(), Event()
    calls = []

    def decode(pcm):
        calls.append(pcm.tolist())
        if len(calls) == 1:
            entered.set()
            assert release.wait(5)
        return log(str(int(pcm.sum())))

    engine = client(monkeypatch, decode)
    a, b = EndpointSession(engine), EndpointSession(engine)
    a.accept_audio(np.ones(3, np.float32))
    b.accept_audio(np.full(2, -1, np.float32))
    a.accept_audio(np.zeros(2, np.float32))
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(a.finish)
        try:
            assert entered.wait(5)
            for op in (a.finish, a.reset, a.close, a.cancel):
                with pytest.raises(RuntimeError, match='busy'):
                    op()
            b.accept_audio(np.ones(1, np.float32))
            second = pool.submit(b.finish)
            assert engine._lock.locked() and len(calls) == 1
        finally:
            release.set()
        assert first.result().result.text == '3' and second.result().result.text == '-1'
    assert calls == [[1, 1, 1, 0, 0], [-1, -1, 1]]


def test_file_timings_length_warning_and_bad_log(monkeypatch):
    ticks = iter([0, 7, 8, 10, 40])
    pcm = np.zeros(5, np.float32)
    decode = Mock(return_value=log(capped=True))
    engine = client(monkeypatch, decode)
    monkeypatch.setattr(transcriber, 'load_pcm', lambda path: pcm)
    with monkeypatch.context() as m:
        m.setattr(transcriber, 'perf_counter_ns', lambda: next(ticks)*1_000_000)
        result = engine.transcribe_file_result('clip')
    assert result.timings_ms == dict(file_read=7, input=1, lock_wait=2, decode=30, total=40)
    assert result.truncated and result.decisions == result.cap == 224
    assert result.steps == 223 and result.stop_reason == 'length'
    with pytest.warns(RuntimeWarning, match='truncated at 224'):
        assert engine.transcribe_file('clip') == 'example'
    for field, value in [('prompt', []), ('steps', 2), ('stop_reason', 'length'), ('scalar_stop_checks', 3)]:
        decode.return_value = {**log(), field: value}
        with pytest.raises(ValueError, match='inconsistent'):
            engine.transcribe_result(pcm)


@pytest.fixture
def demo():
    if not (ROOT / 'examples/live_endpoint.py').exists() and not (ROOT / '.git').exists():
        pytest.skip('example omitted from source-only staging bundle')
    from examples import live_endpoint
    return live_endpoint


def test_recording_requires_exact_file_and_pcm(demo):
    if not (ROOT / 'results/optimized/demo.json').exists() and not (ROOT / '.git').exists():
        pytest.skip('historical JSON omitted from source-only staging bundle')
    with pytest.raises(ValueError, match='exact public'):
        demo.RecordedFixture('different file')
    with pytest.raises(ValueError, match='buffered PCM'):
        demo.RecordedFixture(demo.FIXTURE['sha256']).transcribe_result(np.zeros(49600, np.float32))


def test_replay_clocks(demo, monkeypatch):
    now = 0

    def sleep(seconds):
        nonlocal now
        now += round(seconds * 1e9) + 7_000_000  # late marker packet AND late final packet

    for module in (demo, endpoint):
        monkeypatch.setattr(module, 'perf_counter_ns', lambda: now)
    monkeypatch.setattr(demo, 'sleep', sleep)
    engine = client(monkeypatch, lambda pcm: log())
    final, receipt = demo.replay(engine, np.zeros(6173, np.float32), chunk_samples=317,
                                 speech_end_sample=573, pause_ms=350)
    assert final.samples == 6173 and final.speech_end_ns == 573 * 62500
    assert receipt['marker_packet_ns'] > final.speech_end_ns + 7_000_000
    assert final.endpoint_wait_ms == 357 and receipt['speech_end_to_receipt_ms'] == 357
    _, receipt = demo.replay(engine, np.ones(160, np.float32), chunk_samples=8192)
    assert receipt['speech_end_to_receipt_ms'] is None
