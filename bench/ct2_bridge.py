"""Diagnostic A/B at CTranslate2's public encoder-output boundary, not a new backend.

No monkey-patching, binary replacement or inferred CT2 cached-step counts. The
bridge replaces *all* text generation, including the prompt, not just CT2 GEMMs.
"""
import argparse
from pathlib import Path
from statistics import median

import torch
from faster_whisper.audio import pad_or_trim
from faster_whisper.tokenizer import Tokenizer
from whisper.normalizers import EnglishTextNormalizer

from wmk.audio import load_pcm
from wmk.contract import clips, write_json, sha
from wmk.holdout import HOLDOUT, files as holdout_files
from wmk.environment import identity, configure
from wmk.inference import Pipeline
from wmk.models import load_faster, load_openai
from wmk.options import FASTER
from .benchmark import rotate, wall, assert_verified


class FromFeatures(Pipeline):
    def _features(self, storage, phases):
        # The StorageView remains alive through the complete synchronous decode.
        # CT2 returns a ready buffer; wall() also waits on the whole device.
        features=torch.as_tensor(storage,device='cuda')
        if (features.shape!=(1,1500,1280) or features.dtype!=torch.float16
                or features.data_ptr()!=storage.__cuda_array_interface__['data'][0]):
            raise RuntimeError('expected a zero-copy FP16 CT2 view on this device')
        return features


def encode(fw,path):
    features=fw.feature_extractor(load_pcm(path))
    length=min(fw.feature_extractor.nb_max_frames,features.shape[-1]-1)
    return fw.encode(pad_or_trim(features[:,:length]))


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--holdout',type=Path,help='verified trial directory; use reserved PRO speakers')
    args=ap.parse_args()
    if args.out.exists(): raise FileExistsError(args.out)
    configure()
    if args.holdout: assert_verified(args.holdout,identity(),'development')
    pipe=FromFeatures(load_openai())
    fw=load_faster()
    tok=Tokenizer(fw.hf_tokenizer,fw.model.is_multilingual,task='transcribe',language='en')
    prompt=fw.get_prompt(tok,[],without_timestamps=True)
    if prompt!=pipe.ids['prompt']: raise ValueError('prompt mismatch')
    normalize=EnglishTextNormalizer()
    # At temperature zero the pinned Python wrapper takes the greedy branch,
    # not the sampling-temperature parameter (top-k defaults to one).
    opts=dict(beam_size=1,patience=1,length_penalty=1.0,repetition_penalty=1.0,
              no_repeat_ngram_size=0,max_length=fw.max_length,return_scores=True,
              return_no_speech_prob=True,suppress_blank=True,suppress_tokens=pipe.ids['always'],
              max_initial_timestamp_index=50)
    evidence=dict(**identity(),prompt=prompt,ct2_generate=opts,clip_results=[],status='INCOMPLETE')
    if args.holdout: evidence['manifest_sha256']=sha(HOLDOUT)
    for i,(clip,path) in enumerate(holdout_files() if args.holdout else clips('debug')):
        segments,info=fw.transcribe(str(path),**dict(FASTER,suppress_tokens=[-1]))
        segments=list(segments)
        stock_ids=[t for s in segments for t in s.tokens]
        if sorted(info.transcription_options.suppress_tokens)!=opts['suppress_tokens']:
            raise ValueError('suppress mismatch')
        shared=encode(fw,path)
        torch.cuda.synchronize()
        baseline=pipe._features(shared,None).clone()
        meta=dict(clip_id=clip['id'],clip_sha256=clip['sha256'],stock_ids=stock_ids,
                  stock_text=''.join(s.text for s in segments),normalized_reference=normalize(clip['text']),samples=[])
        evidence['clip_results'].append(meta)
        def invoke(name,scope):
            x=shared if scope=='encoded' else encode(fw,path)
            if name=='bridge':
                out=pipe._run(x,'full')
                return [t for t in out['selected_ids'] if t!=pipe.ids['eot']],out['text']
            out=fw.model.generate(x,[prompt],**opts)[0]
            ids=list(out.sequences_ids[0])
            return ids,tok.decode(ids).strip()
        for scope in ('encoded','file'):
            for rep in range(-1,5 if args.holdout else 10):
                for name in rotate(['ct2','bridge'],i+rep):
                    (ids,text),ms=wall(lambda:invoke(name,scope))
                    if rep>=0:
                        meta['samples'].append(dict(scope=scope,engine=name,rep=rep,latency_ms=ms,
                                                    ids=ids,text=text,normalized=normalize(text)))
                    if name=='ct2' and ids!=stock_ids and not args.holdout:
                        write_json(args.out,evidence)
                        raise AssertionError('CT2 control failed to reproduce the stock file decode')
            a,b=[median(r['latency_ms'] for r in meta['samples'] if r['scope']==scope and r['engine']==n)
                 for n in ('ct2','bridge')]
            print(clip['id'],scope,'ct2',round(a,2),'bridge',round(b,2),'reduction',round(1-b/a,4),flush=True)
        if not torch.equal(baseline,pipe._features(shared,None)):
            raise AssertionError('encoder features were modified')
        meta['control_matches_stock']=all(row['ids']==stock_ids for row in meta['samples'] if row['engine']=='ct2')
        meta['same_ids']=all(row['ids']==stock_ids for row in meta['samples'])
        meta['same_normalized']=all(row['normalized']==normalize(meta['stock_text']) for row in meta['samples'])
        write_json(args.out,evidence)
    evidence['status']='PASS' if all(c['control_matches_stock'] for c in evidence['clip_results']) else 'FAIL'
    write_json(args.out,evidence)
    if evidence['status']!='PASS': raise RuntimeError('CT2 direct control disagreed with stock API; see raw data')


if __name__=='__main__': main()
