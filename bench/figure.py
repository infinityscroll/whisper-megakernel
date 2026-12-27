"""Draw the PRO pilot from raw JSONL with the same provenance gates as the table."""
from html import escape
from statistics import median
import math

import numpy as np

from .pro_report import load, report
from .report import MODES, clip_medians, corpus, firsts
from wmk.contract import ROOT, SPEC, read_json
from wmk.holdout import HOLDOUT


LABELS = {'full':'Full megakernel', 'layerwise':'One launch per layer', 'reference':'Same-wrapper OpenAI',
          'faster-whisper':'faster-whisper', 'openai-decode':'OpenAI decode',
          'openai-transcribe':'OpenAI transcribe'}


def graphic(root):
    # Reject partial data rather than plotting it as a result.
    if not (root/'pro-holdout-1/evidence.json').is_file():
        return ('<svg xmlns="http://www.w3.org/2000/svg" width="720" height="90">'
                '<rect width="100%" height="100%" fill="white"/>'
                '<text x="18" y="51" font-size="18">Whisper large-v3 · RTX PRO 6000 pilot: not run</text></svg>\n')
    report(root)
    env=read_json(root/'environment.json')
    clips={r['id']:r for r in read_json(HOLDOUT)['clips']}
    data,_=load(root,'pro-holdout',clips,SPEC['modes'],env)
    lat={m:clip_medians(data[m],'latency_ms') for m in MODES}
    left,right=231,715
    worst=max(max(xs) for xs in lat.values())
    stride=max(25,math.ceil(worst/5/50)*50)
    scale=(right-left)/(5*stride)
    ink,muted,rule='#152d39','#415961','#cad6d3'
    rows=[]
    def text(x,y,body,size=15,color=ink,anchor='start',weight=400):
        rows.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(body))}</text>')
    def line(x,y,x1,y1,c=rule,w=1):
        rows.append(f'<line x1="{x:.2f}" y1="{y}" x2="{x1:.2f}" y2="{y1}" stroke="{c}" stroke-width="{w}"/>')
    rows.append('<rect width="100%" height="100%" fill="#fcfcf8"/>')
    text(30,38,'Whisper large-v3  /  Same-process file comparison',26,weight=700)
    text(30,66,'RTX PRO 6000 Blackwell Server Edition  ·  FP16  ·  batch 1  ·  English greedy  ·  LibriSpeech dev-clean',16,muted)
    text(30,96,'32 speakers, one clip each. Bars: median across clips. Dots: per-clip medians. Vertical marks: p95.',15,muted)
    line(30,113,1010,113)
    text(30,140,'Decoder path',15,weight=650)
    text(left,140,'Milliseconds per file · lower is better',15,weight=650)
    for x,label in [(814,'Median'),(908,'p95'),(1010,'WER')]: text(x,140,label,15,ink,'end',650)
    for j in range(6):
        x=left+j*stride*scale
        line(x,154,x,504)
        text(round(x),529,str(stride*j),14,muted,'middle')
    for i,m in enumerate(sorted(MODES,key=lambda s:median(lat[s]))):
        y=172+59*i
        col='#166b65' if m=='full' else '#a64e27' if m=='faster-whisper' else '#587080'
        text(30,y+10,LABELS[m],16,col,weight=650 if m in ('full','faster-whisper') else 500)
        p50=median(lat[m]); p95=np.quantile(lat[m],.95)
        rows.append(f'<rect x="{left}" y="{y-7}" width="{p50*scale:.2f}" height="16" fill="{col}"/>')
        for value in lat[m]:
            rows.append(f'<circle cx="{left+value*scale:.2f}" cy="{y+20}" r="3.1" fill="{col}" fill-opacity=".58"/>')
        line(left+p95*scale,y-10,left+p95*scale,y+24,ink,2)
        e,w=corpus(list(firsts(data[m]).values()))
        text(814,y+10,f'{p50:.2f}',16,ink,'end',600)
        text(908,y+10,f'{p95:.2f}',16,muted,'end')
        text(1010,y+10,f'{e/w:.2%}',16,muted,'end')
    line(30,548,1010,548)
    text(30,575,'Two rotated runs × five passes per clip and mode. Same Python process; separate workers gave a smaller lead.',15,muted)
    text(30,600,'Normalized word error rate counts each clip once. Development GPU only; not a desktop RTX 5090 result.',15,muted)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1040 624" width="1040" height="624" '
            'role="img" aria-labelledby="title" font-family="system-ui,sans-serif" style="font-variant-numeric:tabular-nums">\n'
            '<title id="title">File latency and normalized WER on 32 dev-clean clips, RTX PRO 6000 Blackwell</title>\n'
            +'\n'.join(rows)+'\n</svg>\n')


if __name__=='__main__':
    (ROOT/'docs/pro-pilot.svg').write_text(graphic(ROOT/'results/optimized'))
