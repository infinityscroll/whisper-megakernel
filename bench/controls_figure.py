"""Forest plot of separately timed comparisons on the same validation speakers."""
from html import escape
from statistics import median
import math
from .bridge_report import bridge_rows, shared_input, isolated_samples
from .report import pairs, paired_reduction
from .pro_report import report, load
from wmk.contract import ROOT, SPEC, read_json
from wmk.holdout import HOLDOUT


def draw(root):
    if not (root/'isolation.json').is_file():
        return '<svg xmlns="http://www.w3.org/2000/svg" width="600" height="70"><text x="20" y="40">Whisper large-v3 sensitivity: not run</text></svg>\n'
    report(root)
    env=read_json(root/'environment.json')
    clips={c['id']:c for c in read_json(HOLDOUT)['clips']}
    primary,_=load(root,'pro-holdout',clips,SPEC['modes'],env)
    shared=shared_input(root/'pro-audio-0',clips,env)
    isolated=isolated_samples(root,clips,env)
    ct2=bridge_rows(read_json(root/'bridge.json'),clips,5)
    comparisons=[
        ('Full vs faster-whisper','Separate workers · stock file API',isolated['full'],isolated['faster-whisper']),
        ('Full vs faster-whisper','Same process · stock file API',primary['full'],primary['faster-whisper']),
        ('Full vs faster-whisper','Same process · identical file reader',shared['full'],shared['faster-shared-audio']),
        ('Full vs one launch per layer','Same wrapper · only partition changes',primary['full'],primary['layerwise']),
        ('Hybrid vs direct CT2','Identical GPU encoder output → text',ct2['encoded','bridge'],ct2['encoded','ct2']),
        ('Hybrid vs direct CT2','Same reader and CT2 encoder · whole file',ct2['file','bridge'],ct2['file','ct2'])]
    stats=[]
    for label,description,left,right in comparisons:
        g=pairs(left,right)
        x=[median(a['latency_ms'] for a,b in group) for group in g]
        y=[median(b['latency_ms'] for a,b in group) for group in g]
        reduction,ci=paired_reduction(x,y)
        stats.append((label,description,median(x),median(y),100*reduction,100*ci[0],100*ci[1]))
    lo=10*math.floor(min(0,min(r[-2] for r in stats))/10)
    hi=10*math.ceil(max(20,max(r[-1] for r in stats))/10)
    def px(v): return 356+405*(v-lo)/(hi-lo)
    ink='#182f39';muted='#405765';accent='#09695f';line='#d7deda'
    parts=['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="626" viewBox="0 0 1090 626" font-family="system-ui,sans-serif" style="font-variant-numeric:tabular-nums" role="img" aria-labelledby="title">',
           '<title id="title">Whisper large-v3 latency reduction by control on 32 independent RTX PRO 6000 development files</title>',
           '<rect width="100%" height="100%" fill="#fbfcf8"/>']
    def text(x,y,t,size=15,weight=400,color=ink,anchor='start'):
        parts.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" text-anchor="{anchor}">{escape(t)}</text>')
    def rule(x1,y1,x2,y2,color=line,w=1,dash='none'):
        parts.append(f'<line x1="{x1:.2f}" y1="{y1}" x2="{x2:.2f}" y2="{y2}" stroke="{color}" stroke-width="{w}" stroke-dasharray="{dash}"/>')
    text(30,40,'Whisper large-v3: which latency advantage survived?',27,650)
    text(30,70,'RTX PRO 6000 Blackwell Server Edition · FP16 · English greedy · batch 1 · 32 dev-clean speakers',16,400,muted)
    text(30,99,'Points: reduction in warm median time. Lines: 95% paired speaker bootstrap intervals. Positive favors the first path.',15,400,muted)
    rule(30,117,1060,117)
    text(30,147,'Comparison and timed boundary',15,650)
    text(356,147,'Latency reduction (%)',15,650)
    for x,t in [(856,'Change'),(956,'First ms'),(1060,'Other ms')]: text(x,147,t,15,650,ink,'end')
    for v in range(lo,hi+1,10):
        rule(px(v),168,px(v),520,'#647b81' if v==0 else '#a96536' if v==20 else line,1.4 if v in (0,20) else 1,'5 4' if v==20 else 'none')
        text(px(v),544,str(v),14,600 if v==20 else 400,'#914d1b' if v==20 else muted,'middle')
    for i,(label,desc,a,b,v,l,h) in enumerate(stats):
        color=accent if i<3 else '#375d87' if i==3 else '#6b527d'
        y=191+i*60
        text(30,y,label,16,630,color);text(30,y+19,desc,14,400,muted)
        rule(px(l),y+4,px(h),y+4,color,3)
        for j in (l,h): rule(px(j),y-2,px(j),y+10,color,2)
        parts.append(f'<circle cx="{px(v):.2f}" cy="{y+4}" r="6" stroke="#fbfcf8" stroke-width="1.2" fill="{color}"/>')
        for j,(x,t) in enumerate([(856,f'{v:+.2f}%'),(956,f'{a:.2f}'),(1060,f'{b:.2f}')]): text(x,y+9,t,16,650 if j==0 else 400,color if j==0 else ink,'end')
    rule(30,559,1060,559)
    text(30,583,'Per-clip medians: 10 passes for the six-mode study (rows 2, 4); 5 for other checks. Dashed line: 20% goal.',14,400,muted)
    text(30,607,'Hybrid = CT2 encoder + OpenAI prompt + full kernel. Comparisons are separate, not additive. No RTX 5090 results.',14,400,muted)
    return '\n'.join(parts+['</svg>',''])


if __name__=='__main__':
    (ROOT/'docs/controls.svg').write_text(draw(ROOT/'results/optimized'))
