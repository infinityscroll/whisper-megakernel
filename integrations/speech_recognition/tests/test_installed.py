"""Run against the installed distribution, not a checkout on PYTHONPATH."""

import subprocess
import sys
import wave
from hashlib import sha256
from importlib.metadata import distribution
from unittest.mock import Mock

import numpy as np
import pytest
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins


def test_wheel_preserves_upstream_module_and_notice():
    # SHA-256 of `git show e02a8b61:<path>` in infinityscroll/speech_recognition.
    expected = {
        "speech_recognition_pcm_plugin.py": "7e4e639d207fe0bcb19ca64d3ee319b22188cdde308afdf68cec89637a3e4b2f",
        "LICENSE.txt": "4aa04a4e6f8d0481a3469c89c37b56508a6d33442a2f930644337d93f2529a65",
    }
    package = distribution("speech-recognition-pcm-example")
    assert package.metadata["Author"] == "infinityscroll"
    assert package.metadata["License-Expression"] == "BSD-3-Clause"
    for name, digest in expected.items():
        (installed,) = [item for item in package.files if item.name == name]
        assert sha256(installed.locate().read_bytes()).hexdigest() == digest


def test_discovery_is_opt_in_and_lazy(tmp_path):
    # Start with no imports from pytest or the source tree. Exercise the actual
    # entry point and plugin manager, including the binding to an existing instance.
    subprocess.run([sys.executable, "-I", "-c", """
from importlib.metadata import entry_points
import sys
import speech_recognition as sr
from speech_recognition.experimental.plugins import load_recognizer_plugins

(entry,) = entry_points(group="speech_recognition", name="local_pcm")
assert entry.value == "speech_recognition_pcm_plugin"
recognizer = sr.Recognizer()
assert not hasattr(recognizer, "recognize_local_pcm")
assert entry.value not in sys.modules
load_recognizer_plugins()
assert recognizer.recognize_local_pcm.__func__ is entry.load().recognize_local_pcm
assert not {"numpy", "torch", "wmk", "vox"}.intersection(sys.modules)
"""], check=True, cwd=tmp_path)


@pytest.fixture(scope="module")
def recognize():
    load_recognizer_plugins()
    try:
        yield sr.Recognizer().recognize_local_pcm
    finally:
        del sr.Recognizer.recognize_local_pcm


def test_record_and_resample_a_wav(tmp_path, recognize):
    path = str(tmp_path / "8khz.wav")
    with wave.open(path, "wb") as out:
        out.setparams((1, 2, 8000, 0, "NONE", "not compressed"))
        out.writeframes(np.array([-32768, 0, 16384], dtype="<i2").tobytes())
    audio = sr.AudioData.from_file(path)
    model = Mock()
    model.transcribe.return_value = ""
    assert recognize(audio, transcriber=model) == ""
    samples = model.transcribe.call_args.args[0]
    assert samples.dtype == np.float32
    np.testing.assert_array_equal(samples, [-1.0, -0.5, 0.0, 0.25, 0.5])
    assert model.transcribe.call_args.kwargs == {"sample_rate": 16000}


def test_missing_model_and_incomplete_frame(recognize):
    audio = sr.AudioData(b"\x00", 16000, 2)
    with pytest.raises(TypeError, match="transcriber"):
        recognize(audio)
    model = Mock()
    with pytest.raises(ValueError):
        recognize(audio, transcriber=model)
    model.transcribe.assert_not_called()


@pytest.mark.parametrize("count", [0, 480001])
def test_defer_length_limits_to_the_client_without_trimming(recognize, count):
    model = Mock()
    model.transcribe.side_effect = ValueError("invalid window")
    audio = sr.AudioData(b"\0\0" * count, 16000, 2)
    with pytest.raises(ValueError, match="invalid window"):
        recognize(audio, transcriber=model)
    model.transcribe.assert_called_once()
    assert model.transcribe.call_args.args[0].shape == (count,)
