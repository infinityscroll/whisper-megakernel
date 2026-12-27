"""Isolate waveform- vs mel-padding on public clips. CPU policy probe, NOT TRTLLM execution."""
import argparse
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path

from wmk.audio import load_pcm
from wmk.contract import clips, sha


def probe():
    import numpy as np
    import torch
    import whisper

    torch.set_num_threads(1)
    receipt = dict(scope=__doc__, torch=str(torch.__version__), whisper=importlib.metadata.version('openai-whisper'),
                   driver_sha256=sha(Path(__file__)), records=[])
    if receipt['whisper'] != '20250625':
        raise ValueError('pin openai-whisper==20250625')
    for clip, path in clips('debug'):
        x=load_pcm(path)
        # Same implementation, filters, Hann window and FP16 casts. Vary only where zero padding occurs.
        n=len(x)//160
        full=whisper.log_mel_spectrogram(x,n_mels=128,padding=480000)
        ref=whisper.pad_or_trim(full[:, :n],3000).half()
        padded=whisper.log_mel_spectrogram(np.pad(x,(0,480000-len(x))),n_mels=128).half()
        if ref.shape != padded.shape or padded.shape != (128,3000):
            raise ValueError('wrong audio window')
        delta=padded.float()-ref.float()
        receipt['records'].append(dict(clip=clip['id'], flac_sha256=clip['sha256'], samples=len(x),
               pcm_sha256=sha256(x.astype('<f4',copy=False).tobytes()).hexdigest(), content_frames=n,
               different_content_bins=(delta[:,:n]!=0).sum().item(),different_tail_bins=(delta[:,n:]!=0).sum().item(),
               total_tail_bins=128*(3000-n), max_abs=delta.abs().max().item()))
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    o=p.parse_args()
    result=probe()
    with o.out.open('x') as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write('\n')
    print(result['records'])
