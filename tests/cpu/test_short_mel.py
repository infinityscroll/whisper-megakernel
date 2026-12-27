from unittest.mock import Mock
import pytest
from wmk.short_mel import HOP, TAIL, WINDOW, dimensions
from wmk import transcriber
from bench.client_plan import application


def test_all_legal_lengths_keep_an_empty_frame_after_every_real_one():
    for n in range(1,480001):
        count,total = dimensions(n)
        assert count == n//HOP and total == (n+TAIL)//HOP
        assert (total-1)*HOP-WINDOW//2 >= n
        assert total*HOP + WINDOW//2 - (n + TAIL) < TAIL
    for n in (0,480001):
        with pytest.raises(ValueError):
            dimensions(n)


def test_short_is_explicit_and_keeps_the_direct_decoder(monkeypatch):
    initialize = Mock()
    monkeypatch.setattr(transcriber,'_open',initialize)
    with pytest.raises(ValueError):
        transcriber.Transcriber(encoder='faster-whisper',frontend='short')
    with pytest.raises(ValueError):
        transcriber.Transcriber(frontend='short',decoder='graph32')
    initialize.assert_not_called()
    engine = transcriber.Transcriber(frontend='short')
    initialize.assert_called_once_with('openai',frontend='short',decoder='full')
    assert (engine.frontend,engine.decoder) == application('wmk-openai','short') == ('short','full')
    assert application('wmk-ct2','short') == ('eager','full')
