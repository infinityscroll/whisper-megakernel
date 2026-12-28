"""Isolated CPU reader experiment for trusted local audio files."""
import hashlib
import os
from pathlib import Path
import struct

import numpy as np

from wmk import audio
from wmk.contract import check_audio


_WAV = struct.Struct('<4sI8sIHHIIHH4sI')


def _float32(pcm):
    samples = pcm.astype(np.float32)
    samples *= 1.0 / 32768.0
    return samples


def _wav(src, header):
    if len(header) != _WAV.size:
        raise ValueError('short WAV header')
    (_, riff_size, _, fmt_size, codec, channels, rate, byte_rate, align,
     bits, chunk, size) = _WAV.unpack(header)
    if (fmt_size, codec, channels, rate, bits, chunk) != (16, 1, 1, 16000, 16, b'data'):
        return None
    if (byte_rate, align) != (32000, 2) or size % 2:
        raise ValueError('invalid PCM packing')
    check_audio(size // 2)
    end = os.fstat(src.fileno()).st_size
    if riff_size + 8 != end or end < _WAV.size + size:
        raise ValueError('inconsistent WAV length')
    if end > _WAV.size + size:
        # A valid trailing chunk is a different layout, not part of the PCM.
        src.seek(_WAV.size + size)
        while src.tell() < end:
            extra = src.read(8)
            if len(extra) != 8:
                raise ValueError('short WAV chunk')
            length = int.from_bytes(extra[4:], 'little')
            if src.seek(length + length % 2, os.SEEK_CUR) > end:
                raise ValueError('short WAV chunk payload')
        return None
    raw = src.read(size)
    if len(raw) != size:
        raise ValueError('short PCM read')
    return _float32(np.frombuffer(raw, dtype='<i2'))


def _flac(src, header):
    try:
        import soundfile as sf
    except (ImportError, OSError):
        return None
    # STREAMINFO must be first. Its packed fields are 20/3/5/36 bits;
    # channels and bits per sample are stored minus one.
    if len(header) < 42 or header[4] & 127 or header[5:8] != b'\x00\x00\x22':
        raise ValueError('invalid FLAC STREAMINFO')
    info = int.from_bytes(header[18:26], 'big')
    if (info >> 44, (info >> 41) & 7, (info >> 36) & 31) != (16000, 0, 15):
        return None
    frames = info & ((1 << 36) - 1)
    check_audio(frames)
    # libsndfile may clamp reads to a falsely short declared count. Require
    # STREAMINFO's checksum of the complete little-endian PCM as well.
    digest = header[26:42]
    if not any(digest):
        raise ValueError('missing FLAC PCM checksum')
    src.seek(0)
    with sf.SoundFile(src) as stream:
        if (stream.format, stream.subtype, stream.samplerate, stream.channels,
                stream.frames) != ('FLAC', 'PCM_16', 16000, 1, frames):
            raise ValueError('FLAC decoder metadata mismatch')
        pcm = stream.read(frames, dtype='int16')
    if pcm.shape != (frames,) or hashlib.md5(
            pcm.astype('<i2', copy=False), usedforsecurity=False).digest() != digest:
        raise ValueError('incomplete or inconsistent FLAC PCM')
    return _float32(pcm)


def read_native(path, *, flac=False):
    """Return (mono f32 samples, reader); never retry a failed native decode."""
    with Path(path).open('rb') as src:
        header = src.read(_WAV.size)
        if header[:4] == b'RIFF' and header[8:16] == b'WAVEfmt ':
            samples = _wav(src, header)
            if samples is not None:
                return samples, 'wav'
        elif flac and header.startswith(b'fLaC'):
            samples = _flac(src, header)
            if samples is not None:
                return samples, 'soundfile'
    return audio.load_pcm(path), 'pyav'


class Wave16:
    """Opt-in file adapter. Only conventional PCM16 mono 16 kHz WAV is accepted.

    This does not load another model or support automatic format substitution.
    For other formats use the original resident client's file API directly.
    """
    def __init__(self, resident):
        self.resident = resident

    def transcribe_file_result(self, path, *, profile=False):
        from dataclasses import replace
        from time import perf_counter_ns

        start = perf_counter_ns()
        with Path(path).open('rb') as src:
            header = src.read(_WAV.size)
            samples = _wav(src, header) if header[:4] == b'RIFF' and header[8:16] == b'WAVEfmt ' else None
        if samples is None:
            raise ValueError('Wave16 needs a canonical 16 kHz mono PCM16 WAV; use the original client otherwise')
        read_ms = (perf_counter_ns() - start) / 1e6
        result = self.resident.transcribe_result(samples, profile=profile)
        timing = dict(result.timings_ms, file_read=read_ms, total=(perf_counter_ns() - start) / 1e6)
        return replace(result, timings_ms=timing)

    def transcribe_file(self, path):
        import warnings
        result = self.transcribe_file_result(path)
        if result.truncated:
            warnings.warn('transcript truncated; inspect transcribe_file_result', RuntimeWarning, stacklevel=2)
        return result.text
