"""Paced PCM replay to one completed Whisper utterance. No microphone required."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter_ns, sleep

import numpy as np

from wmk.audio import load_pcm
from wmk.contract import DATA, ROOT, read_json, sha
from wmk.endpoint import EndpointSession
from whisper_megakernel import load, TranscriptionResult


FIXTURE = next(c for c in read_json(ROOT / 'manifests/audio.json')['clips']
               if c['id'] == '174-84280-0009' and c['split'] == 'debug')
PCM_SHA256 = '3cb0969c9a99f0124d8f9a7eacfaedbc3ed641dfbffc29a176e039caa680d086'
NS_PER_SAMPLE = 62_500  # 16 kHz


class RecordedFixture:
    """Exercise delivery on CPU. Never return an old transcript for different PCM."""

    def __init__(self, file_sha256):
        self.row = read_json(ROOT / 'results/optimized/demo.json')
        if file_sha256 != FIXTURE['sha256'] or file_sha256 != self.row['clip_sha256']:
            raise ValueError('--recorded requires the exact public 174-84280-0009.flac fixture')

    def transcribe_result(self, samples):
        digest = hashlib.sha256(np.asarray(samples, dtype='<f4').tobytes()).hexdigest()
        if digest != PCM_SHA256:
            raise ValueError('buffered PCM does not match the recorded fixture')
        return TranscriptionResult.from_log(self.row, backend='recorded-fixture', timings_ms={})


def wait_until(target_ns):
    remaining = target_ns - perf_counter_ns()
    if remaining > 0:
        sleep(remaining / 1e9)


def replay(engine, pcm, *, chunk_samples, speech_end_sample=None, pause_ms=None):
    """Play a single turn. Time the source marker separately from packet arrival."""
    if chunk_samples < 1:
        raise ValueError('chunk_samples must be positive')
    if speech_end_sample is not None and not 0 < speech_end_sample <= len(pcm):
        raise ValueError('speech end is outside this clip')
    if pause_ms is not None and (speech_end_sample is None
                                 or speech_end_sample + 16 * pause_ms != len(pcm)):
        raise ValueError('this replay needs a single complete turn, including its pause')
    session = EndpointSession(engine)
    speech_end_ns = marker_packet_ns = None
    final = None
    start_ns = perf_counter_ns()
    for first in range(0, len(pcm), chunk_samples):
        end = min(first + chunk_samples, len(pcm))
        wait_until(start_ns + end * NS_PER_SAMPLE)  # no packet before its last sample
        packet_ns = perf_counter_ns()
        if speech_end_sample is not None and first < speech_end_sample <= end:
            # A late wakeup must not move the source clock or erase endpoint wait.
            speech_end_ns = start_ns + speech_end_sample * NS_PER_SAMPLE
            marker_packet_ns = packet_ns
        session.accept_audio(pcm[first:end])
        if pause_ms is not None and speech_end_ns is not None:
            final = session.finish_on_pause(speech_end_sample=speech_end_sample,
                                            speech_end_ns=speech_end_ns, pause_ms=pause_ms)
    if pause_ms is None:
        final = session.finish(speech_end_ns=speech_end_ns)
    received_ns = perf_counter_ns()  # the caller has text, before formatting or printing
    if final is None or final.samples != len(pcm):
        raise RuntimeError('incomplete turn')
    session.close()
    return final, dict(start_ns=start_ns, marker_packet_ns=marker_packet_ns,
                       final_packet_ns=packet_ns, received_ns=received_ns,
                       endpoint_to_receipt_ms=(received_ns-final.endpoint_ns)/1e6,
                       speech_end_to_receipt_ms=None if speech_end_ns is None else
                       (received_ns-speech_end_ns)/1e6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--encoder', choices=['openai', 'faster-whisper'], default='openai')
    modes.add_argument('--recorded', action='store_true',
                       help='CPU diagnostic: verified fixture + archived text, NOT inference')
    parser.add_argument('--frontend', choices=['short','eager','graph'], help='explicit frontend override')
    parser.add_argument('--decoder', choices=['full','graph32'], default='full')
    parser.add_argument('--audio', type=Path, help='one complete utterance, default: public debug FLAC')
    parser.add_argument('--chunk-samples', type=int, default=320)
    parser.add_argument('--speech-end-sample', type=int, help='exclusive end offset at 16 kHz')
    args = parser.parse_args()
    if args.recorded and (args.frontend is not None or args.decoder!='full'):
        parser.error('recorded playback does not select a CUDA schedule')
    path = args.audio or DATA / FIXTURE['file']
    digest = sha(path)
    fixture = digest == FIXTURE['sha256']
    if args.audio is None and not fixture:
        parser.error('default debug fixture checksum mismatch')
    marker = args.speech_end_sample
    basis = 'unknown' if marker is None else 'caller-supplied sample offset'
    pause_ms = None
    if fixture and marker is None:
        # Last 10 ms frame above -50 dBFS RMS. Not a human alignment or a VAD.
        marker = 44000
        basis = 'fixture RMS estimate, not ground truth'
        pause_ms = 350
    pcm = load_pcm(path)
    label = 'recorded fixture, NOT inference' if args.recorded else 'CUDA inference'
    engine = RecordedFixture(digest) if args.recorded else load(encoder=args.encoder, frontend=args.frontend, decoder=args.decoder)
    print(json.dumps(dict(event='ready', source=label, clip_sha256=digest, samples=len(pcm),
                          frontend=None if args.recorded else engine.frontend,
                          decoder=None if args.recorded else engine.decoder,
                          chunk_samples=args.chunk_samples, speech_end_sample=marker,
                          speech_end_basis=basis, pause_ms=pause_ms)), flush=True)
    final, receipt = replay(engine, pcm, chunk_samples=args.chunk_samples,
                            speech_end_sample=marker, pause_ms=pause_ms)
    result = final.result
    print(json.dumps(dict(event='final', source=label, backend=result.backend, text=result.text,
                          decisions=result.decisions, cap=result.cap, stop_reason=result.stop_reason,
                          truncated=result.truncated, timings_ms=result.timings_ms or None,
                          speech_end_basis=basis, speech_end_ns=final.speech_end_ns,
                          endpoint_ns=final.endpoint_ns, final_ns=final.final_ns,
                          endpoint_wait_ms=final.endpoint_wait_ms,
                          endpoint_to_final_ms=final.endpoint_to_final_ms,
                          speech_end_to_final_ms=final.speech_end_to_final_ms, **receipt),
                     allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
