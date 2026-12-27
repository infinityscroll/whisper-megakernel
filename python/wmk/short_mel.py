"""Remove only fully silent *unused* STFT frames. Same OpenAI normalization and segment."""
from .contract import check_audio


HOP = 160
WINDOW = 400
# Four extra hops include every frame touching a real sample, plus an all-zero
# frame for the dynamic range calculation. The right reflect padding sees only
# zeros; the left reflect padding still sees the same samples even for n=1.
# Four were mathematically sufficient, but for a 160-sample, final-sample
# impulse the small CPU mel matrix product changed 4 retained FP32 elements.
# Stay above that narrow path and keep (content + extra) mod 64 unchanged
# from the original 3000-frame extension. Verify on the actual CPU library.
TAIL = (3000 % 64) * HOP


def dimensions(samples):
    check_audio(samples)
    content = samples // HOP
    # Frame j has support [160*j-200, 160*j+200). OpenAI discards the
    # extra centered frame. The last kept STFT frame has index content+3.
    total = (samples + TAIL) // HOP
    if (total-1) * HOP - WINDOW//2 < samples or TAIL < WINDOW:
        raise ValueError('insufficient zero tail')
    return content, total


def segment(pcm):
    import whisper
    from whisper.audio import HOP_LENGTH, N_FRAMES, N_FFT, N_SAMPLES
    if (N_FFT, HOP_LENGTH, N_FRAMES, N_SAMPLES) != (WINDOW, HOP, 3000, 480000):
        raise RuntimeError('unsupported Whisper STFT geometry')
    content, total = dimensions(len(pcm))
    mel = whisper.log_mel_spectrogram(pcm, n_mels=128, padding=TAIL)
    if mel.shape != (128, total):
        raise RuntimeError('unexpected short-tail frame count')
    # Do not feed the acoustic tail into the encoder. Its extra frames affected
    # only the common log-mel maximum. Preserve zero padding in *mel* space.
    return whisper.pad_or_trim(mel[:, :content], 3000)
