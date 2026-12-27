"""The application boundary must not depend on an installed CUDA extension."""
from unittest.mock import Mock

import numpy as np
import pytest

from wmk import transcriber as api


def test_opt_in_frontend_and_explicit_rejection(monkeypatch):
    runner = Mock()
    runner.graph_info = {'stages': {'encoder': {'nodes': {'kernel': 3}}}}
    factory = Mock(return_value=runner)
    monkeypatch.setattr(api, '_open', factory)
    with pytest.raises(ValueError, match='frontend'):
        api.Transcriber(frontend='graph', encoder='faster-whisper')
    with pytest.raises(ValueError, match='frontend'):
        api.Transcriber(frontend='auto')
    with pytest.raises(ValueError, match='decoder'):
        api.Transcriber(decoder='graph32')
    factory.assert_not_called()
    engine = api.Transcriber(frontend='graph')
    factory.assert_called_once_with('openai', frontend='graph', decoder='full')
    info = engine.graph_info
    info['stages'].clear()
    assert engine.graph_info['stages'] and engine.frontend == 'graph'


def test_one_resident_backend_and_no_input_mutation(monkeypatch):
    backend = Mock(side_effect=['one', 'two'])
    constructor = Mock(return_value=backend)
    monkeypatch.setattr(api, '_open', constructor)
    raw = np.arange(20, dtype=np.float32) / 20
    samples = raw[::2]
    samples.setflags(write=False)
    before = raw.copy()
    load = Mock(return_value=samples)
    monkeypatch.setattr(api, 'load_pcm', load)
    engine = api.Transcriber(encoder='faster-whisper')
    assert engine.transcribe(samples, sample_rate=16000) == 'one'
    assert engine.transcribe_file('sample.flac') == 'two'
    load.assert_called_once_with('sample.flac')
    constructor.assert_called_once_with('faster-whisper')
    for call in backend.call_args_list:
        pcm, = call.args
        assert pcm.flags.c_contiguous and pcm.flags.writeable
        np.testing.assert_array_equal(pcm, samples)
    np.testing.assert_array_equal(raw, before)


def test_bounds_and_failures(monkeypatch):
    backend = Mock(return_value='')
    monkeypatch.setattr(api, '_open', lambda encoder: backend)
    with pytest.raises(ValueError):
        api.Transcriber(encoder='other')
    engine = api.Transcriber()
    with pytest.raises(ValueError):
        engine.transcribe(np.ones(3, np.float32), sample_rate=8000)
    for samples in [np.zeros(0, np.float32), np.zeros((3, 1), np.float32),
                    np.zeros(1, np.int16), np.zeros(480001, np.float32),
                    np.array([np.nan], np.float32), 'path']:
        with pytest.raises(ValueError):
            engine.transcribe(samples)
    backend.assert_not_called()
    assert engine.transcribe(np.zeros(480000, np.float32)) == ''
    backend.side_effect = RuntimeError('device error')
    with pytest.raises(RuntimeError, match='device error'):
        engine.transcribe(np.zeros(3200, np.float32))
    assert backend.call_count == 2  # no implicit retry or hidden second decoder
