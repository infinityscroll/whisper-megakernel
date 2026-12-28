import struct
import sys
import wave

import numpy as np
import pytest

from whisper_pcm import read_native
from wmk import audio


def signal(n):
    return np.resize(np.array([-32768, -1, 0, 1, 32767], dtype='<i2'), n)


def wav(path, n, rate=16000):
    with wave.open(str(path), 'wb') as out:
        out.setparams((1, 2, rate, n, 'NONE', 'not compressed'))
        out.writeframes(signal(n))


def verify(result, tag, reference):
    samples, reader = result
    assert reader == tag
    assert samples.dtype == np.float32 and samples.shape == reference.shape
    assert samples.astype('<f4').tobytes() == reference.astype('<f4').tobytes()


@pytest.mark.parametrize('n', [1, 65536, 480000])
def test_wav(tmp_path, n):
    path = tmp_path / 'input.bin'
    wav(path, n)
    verify(read_native(path), 'wav', signal(n).astype(np.float32) / 32768.0)


@pytest.fixture
def no_retry(monkeypatch):
    monkeypatch.setattr(audio, 'load_pcm', lambda path: pytest.fail('unexpected retry'))


@pytest.mark.parametrize('n', [0, 480001])
def test_limit(tmp_path, no_retry, n):
    path = tmp_path / 'input.wav'
    wav(path, n)
    with pytest.raises(ValueError):
        read_native(path)


@pytest.mark.parametrize('offset,value', [(4, 10), (28, 1), (32, 1), (40, 9),
                                         (40, 12), (40, 8)])
def test_bad_lengths_and_packing(tmp_path, no_retry, offset, value):
    path = tmp_path / 'input.wav'
    wav(path, 5)
    data = bytearray(path.read_bytes())
    struct.pack_into('<H' if offset == 32 else '<I', data, offset, value)
    path.write_bytes(data)
    with pytest.raises(ValueError):
        read_native(path)


def test_fallback(tmp_path, monkeypatch):
    path = tmp_path / 'audio'
    sentinel = np.ones(1, dtype=np.float32)
    calls = []

    def fallback(p):
        calls.append(p)
        return sentinel

    monkeypatch.setattr(audio, 'load_pcm', fallback)
    wav(path, 5, rate=8000)
    assert read_native(path)[0] is sentinel
    wav(path, 5)
    data = bytearray(path.read_bytes() + b'JUNK\x00\x00\x00\x00')
    struct.pack_into('<I', data, 4, len(data) - 8)
    path.write_bytes(data)
    assert read_native(path)[1] == 'pyav'
    path.write_bytes(b'fLaC')
    assert read_native(path)[1] == 'pyav'
    monkeypatch.setitem(sys.modules, 'soundfile', None)
    assert read_native(path, flac=True)[1] == 'pyav'
    assert calls == [path] * 4


def test_wav_pyav(tmp_path):
    pytest.importorskip('av')
    path = tmp_path / 'audio.wav'
    wav(path, 65536)
    verify(read_native(path), 'wav', audio.load_pcm(path))


@pytest.fixture
def sf():
    return pytest.importorskip('soundfile')


@pytest.mark.parametrize('rate,channels,subtype', [(16000, 1, 'PCM_16'),
                         (8000, 1, 'PCM_16'), (16000, 2, 'PCM_16'), (16000, 1, 'PCM_24')])
def test_flac_pyav(tmp_path, sf, rate, channels, subtype):
    pytest.importorskip('av')
    path = tmp_path / 'audio.flac'
    sf.write(path, signal(20000).reshape(-1, channels), rate, subtype=subtype)
    reference = audio.load_pcm(path)
    verify(read_native(path), 'pyav', reference)
    tag = 'soundfile' if (rate, channels, subtype) == (16000, 1, 'PCM_16') else 'pyav'
    verify(read_native(path, flac=True), tag, reference)


@pytest.mark.parametrize('n', [1, 480000])
def test_flac_bounds(tmp_path, sf, no_retry, n):
    path = tmp_path / 'audio.flac'
    sf.write(path, signal(n), 16000, subtype='PCM_16')
    verify(read_native(path, flac=True), 'soundfile', signal(n).astype(np.float32) / 32768.0)


@pytest.mark.parametrize('damage', ['truncated', 'short', 'checksum', 0, 4999, 5001, 480001])
def test_bad_flac(tmp_path, sf, no_retry, damage):
    path = tmp_path / 'audio.flac'
    sf.write(path, signal(5000), 16000, subtype='PCM_16')
    data = bytearray(path.read_bytes())
    if damage == 'truncated':
        del data[-1:]
    elif damage == 'short':
        del data[20:]
    elif damage == 'checksum':
        data[26:42] = bytes(16)
    else:
        struct.pack_into('>I', data, 22, damage)
    path.write_bytes(data)
    with pytest.raises((ValueError, RuntimeError)):
        read_native(path, flac=True)
