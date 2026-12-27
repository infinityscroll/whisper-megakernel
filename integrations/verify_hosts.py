"""Opt-in end-to-end checks for the proposed utterance adapters, not service benchmarks.

For 'recorder', source the chosen GPU checkout and add the pinned RealtimeSTT
fork to PYTHONPATH. For 'eval', use the separate host environment with the
pinned UltraEval-Audio fork; only its existing subprocess loads CUDA.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf


ROOTS = {'whisper': 'WMK', 'voxtral': 'VOX'}
MODELS = {'whisper': 'large-v3', 'voxtral': 'Voxtral-Mini-4B-Realtime-2602'}


def pcm_sha(x):
    if x.ndim != 1 or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError('invalid audio conversion')
    return sha256(x.astype('<f4', copy=False).tobytes()).hexdigest()


def verify_samples(backend, root, path, expected):
    # Exercise the real file reader of the installed package as well as the host reader.
    cmd = ('from wmk.audio import load_pcm; x=load_pcm(sys.argv[1])' if backend == 'whisper' else
           'import soundfile as sf; x,sr=sf.read(sys.argv[1], dtype="float32"); assert sr==16000')
    cmd = 'import sys,hashlib; '+cmd+'; print(hashlib.sha256(x.astype("<f4",copy=False).tobytes()).hexdigest())'
    if subprocess.check_output([root/'scripts/dist-python.sh','-c',cmd,str(path)],text=True).strip() != expected:
        raise RuntimeError('host and client PCM differ')


def run(backend, mode, temp):
    base = ROOTS[backend]
    root = Path(os.environ[base+'_ROOT']).resolve(strict=True)
    data = Path(os.environ[base+'_DATA']).resolve(strict=True)
    samples = [r for r in json.loads((root/'manifests/audio.json').read_text())['clips'] if r['split']=='debug']
    if len(samples) != 2:
        raise ValueError('expected the two public debug files')
    inputs=[]
    for r in samples:
        path=data/r['file']
        if sha256(path.read_bytes()).hexdigest()!=r['sha256']:
            raise ValueError('wrong fixture')
        x,sr=sf.read(path,dtype='float32')
        if (sr,len(x))!=(16000,r['samples']):
            raise ValueError('invalid fixture clock')
        h=pcm_sha(x)
        wav=temp/(r['id']+'.wav')
        sf.write(wav,x,sr,subtype='PCM_16')
        if pcm_sha(sf.read(wav,dtype='float32')[0])!=h:
            raise ValueError('WAV roundtrip changed PCM')
        for source in (path,wav):
            verify_samples(backend,root,source,h)
        inputs.append((path,wav,x,h))
    out = dict(scope='two debug utterances, final text only',host=mode,backend=backend,soundfile=sf.__version__,
               samples=[r['samples'] for r in samples],pcm_sha256=[x[3] for x in inputs])
    if mode=='recorder':
        from RealtimeSTT.transcription_engines import create_transcription_engine, TranscriptionEngineConfig
        cfg=TranscriptionEngineConfig(model=MODELS[backend],device='cuda',beam_size=1,batch_size=0,vad_filter=False)
        engine=create_transcription_engine(backend+'_megakernel',cfg)
        outputs=[]
        for path,_,x,h in inputs:
            text=engine.transcribe(x).text
            if pcm_sha(x)!=h or not text or engine.backend.transcribe_file(path).strip()!=text:
                raise RuntimeError('recorder/file mismatch')
            outputs.append(text)
        out['text']=outputs
    else:
        import yaml
        from audio_evals.lib.wer import compute_wer
        from audio_evals.utils import make_object
        directory=Path(os.environ['ULTRAEVAL_ROOT']).resolve(strict=True)
        registry=yaml.safe_load((directory/'registry/model/megakernel-asr.yaml').read_text())
        spec,=[r for r in registry.values() if r['args']['backend']==backend]
        engine=make_object(spec['class'],**spec['args'])
        texts=[]
        try:
            process=None
            for path,wav,_,_ in inputs:
                replies=[engine.inference({'audio':str(source),'language':'en'}) for source in (path,wav,path)]
                if not replies[0] or len(set(replies))!=1 or process is not None and process is not engine.process:
                    raise ValueError('worker changed or FLAC/WAV mismatch')
                process=engine.process
                texts.append(replies[0])
        finally:
            engine.release()
        out.update(text=texts,requests=6,reference=[r['text'] for r in samples],
                   ultraeval_wer=compute_wer([r['text'] for r in samples],texts,language='en'))
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('backend',choices=list(ROOTS))
    parser.add_argument('mode',choices=('recorder','eval'))
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    with TemporaryDirectory() as folder:
        result=run(args.backend,args.mode,Path(folder))
        with args.out.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False)
        print(result)
