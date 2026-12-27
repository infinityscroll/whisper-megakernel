"""Summarize the fixed diagnostic trials by paired round. CPU only."""
from statistics import median
from wmk.contract import ROOT, SPEC, read_json
from .report import table


def render(data):
    if not data:
        return 'Not run.\n'
    rows=data['timings']
    if data['status']!='PASS': raise ValueError('incomplete trials')
    cells=[]
    for label,build in data['builds'].items():
        attrs=build['attributes']
        for trial in range(2):
            part=[r for r in rows if r['build']==label and r['trial']==trial]
            if len(part)!=40 or len({(r['clip_id'],r['p'],r['rep']) for r in part})!=40:
                raise ValueError('missing or duplicate trial')
            times=[]
            for p in SPEC['positions']:
                times.append(median(median(r['us'] for r in part if r['p']==p and r['clip_id']==clip)
                                    for clip in sorted({r['clip_id'] for r in part})))
            cells.append([label,trial+1,attrs['threads'],attrs['value_tile'],attrs['load_bits'],
                          attrs['registers_per_thread'],attrs['active_per_sm'],*[f'{x:.1f}' for x in times]])
    return (f"# Fixed development trials on {data['device']}\n\n"
            'FP16 full cached step, microseconds. Median of the two debug clip medians, five paired passes per clip per round. '
            'p=32 synthetic on the short clip; p=128 and 447 synthetic on both. Capacity is occupancy API active CTAs/SM, '
            'not the requested grid. All builds use one requested CTA per detected SM.\n\n'
            +table(['Build','Round','Threads','V columns','Load bits','Regs/thread','Capacity','p=4','p=32','p=128','p=447'],cells)+'\n')


if __name__=='__main__':
    f=ROOT/'results/development/trials.json'
    (ROOT/'docs/trials.md').write_text(render(read_json(f) if f.exists() else None))
