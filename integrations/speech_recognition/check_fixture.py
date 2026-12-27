"""Verify conversion of LibriSpeech dev-clean 174-84280-0009; optional CUDA parity."""

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins


# Source hash from manifests/audio.json. PCM digests cover little-endian float32.
FLAC = "8c4d188dccb3672dc1af51e52c08c01c82349f182babd0c47dd983711247f40c"
PCM = "3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086"
RESAMPLED = "8131677c1ed078e09c4fec4673379e6b263b8434cd038db1e64b4f5be56fe024"


class InspectAudio:
    def transcribe(self, samples, *, sample_rate):
        if sample_rate != 16000 or samples.dtype != np.float32 or samples.ndim != 1:
            raise ValueError("expected mono float32 PCM at 16 kHz")
        return sha256(samples.astype("<f4", copy=False).tobytes()).hexdigest()


def check_audio(path):
    if sha256(path.read_bytes()).hexdigest() != FLAC:
        raise ValueError("expected the unmodified 174-84280-0009.flac from manifests/audio.json")
    audio = sr.AudioData.from_file(str(path))
    if (audio.sample_rate, audio.sample_width) != (16000, 2):
        raise ValueError("expected the 16 kHz, 16-bit fixture")
    # Exercise rate conversion with every other sample. This is not a quality
    # input: interpolation between 24,800 points produces 49,599 samples.
    half = sr.AudioData(np.frombuffer(audio.frame_data, dtype="<i2")[::2].tobytes(), 8000, 2)
    recognize = sr.Recognizer().recognize_local_pcm
    probe = InspectAudio()
    for source, expected in ((audio, PCM), (half, RESAMPLED)):
        actual = recognize(source, transcriber=probe)
        if actual != expected:
            raise ValueError(f"{source.sample_rate} Hz input: unexpected PCM SHA-256 {actual}")
        print(f"CPU conversion {source.sample_rate} -> 16000 Hz: {actual}")
    return audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--engine", choices=("whisper", "whisper-ct2", "voxtral"),
                        help="also compare with the selected prepared CUDA client's file API")
    args = parser.parse_args()
    load_recognizer_plugins()
    audio = check_audio(args.path)
    if args.engine is None:
        return
    if args.engine == "voxtral":
        from vox.transcriber import Transcriber
        model = Transcriber()
    else:
        from wmk.transcriber import Transcriber
        model = Transcriber(encoder="faster-whisper" if args.engine == "whisper-ct2" else "openai")
    text = sr.Recognizer().recognize_local_pcm(audio, transcriber=model)
    if not text.strip() or text != model.transcribe_file(args.path):
        raise RuntimeError("expected matching nonempty text from the plugin and file API")
    print(f"{args.engine} (plugin == file): {text}")


if __name__ == "__main__":
    main()
