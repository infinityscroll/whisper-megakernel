from unittest.mock import Mock
import pytest
import whisper_megakernel as client
from wmk import doctor


def test_loader_preflights_real_role_and_never_retries(monkeypatch):
    init=Mock()
    probe=Mock(return_value=dict(role='development',preset='ordered'))
    monkeypatch.setattr(doctor, 'diagnose',probe)
    monkeypatch.setattr(client, 'Transcriber',init)
    monkeypatch.setenv('WMK_ROLE','development')
    monkeypatch.setenv('WMK_PRESET','ordered')
    client.load()
    probe.assert_called_once_with(role='development',preset='ordered')
    init.assert_called_once_with(encoder='openai',frontend='short',decoder='full')
    client.load(encoder='faster-whisper')
    init.assert_called_with(encoder='faster-whisper',frontend='eager',decoder='full')
    client.load(decoder='graph32')
    init.assert_called_with(encoder='openai',frontend='graph',decoder='graph32')
    client.load(frontend='eager')
    init.assert_called_with(encoder='openai',frontend='eager',decoder='full')
    probe.return_value=dict(role='release',preset='portable')
    client.load()
    init.assert_called_with(encoder='openai',frontend='eager',decoder='full')
    probe.side_effect=RuntimeError('wrong device')
    with pytest.raises(RuntimeError, match='wrong device'):
        client.load()
    assert init.call_count==5
