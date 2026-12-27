"""Fresh graph frontend vs eager, identical debug PCM on one device. Development only."""
import argparse
import json
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch

from wmk.audio import load_pcm
from wmk.contract import clips, sha, write_json
from wmk.doctor import diagnose
from wmk.graph_front import GraphFront
from wmk.inference import Pipeline, Phases, items, mel_for_pcm
from wmk.models import load_openai


class FromPCM(Pipeline):
    def _features(self, pcm, phases):
        return self.model.encoder(mel_for_pcm(pcm)[None])


def all_equal(a, b, name):
    if (a.shape != b.shape or a.dtype != b.dtype or not torch.equal(a.view(torch.uint8), b.view(torch.uint8))
            or not torch.isfinite(a).all().item()):
        raise AssertionError(name + ' changed')


def gate(eager, graph, key, pcm):
    seed = eager.prepare(pcm)
    seed.close()
    graph._prepared.state.self_kv.fill_(float('nan'))
    graph._prepared.state.cross_kv.fill_(float('nan'))
    graph._prepared.state.native_cross.fill_(float('nan'))
    graph._prepared.raw.fill_(float('nan'))
    req = graph.prepare(pcm)
    all_equal(seed.features, req.features, 'encoder')
    all_equal(seed.raw, req.raw, 'prompt raw logits')
    for i, label in enumerate(('K', 'V')):
        all_equal(seed.state.self_kv[:, i, :4], req.state.self_kv[:, i, :4], 'prompt '+label)
        all_equal(seed.state.cross_kv[:, i], req.state.cross_kv[:, i], 'cross '+label)
        all_equal(seed.state.native_cross[:, i], req.state.native_cross[:, i], 'packed cross '+label)
    if req.hooks or any(m._forward_hooks for row in items(graph.model) for m in row):
        raise RuntimeError('stale hook')
    expected = eager.transcribe(pcm, audit=True)
    got = graph.transcribe(pcm, mode=graph.decoder, audit=True)
    if got['mode'] != graph.decoder:
        raise RuntimeError('decoder changed')
    if (any(got[k] != expected[k] for k in expected if k != 'mode') or req.state.position != 4 + got['steps']):
        raise ValueError('selection, stop or cursor mismatch: ' + key)
    return {k: got[k] for k in ('text', 'selected_ids', 'decisions', 'steps', 'stop_reason')}


@torch.inference_mode()
def run(doc, opts):
    doc['build'] = diagnose(role='development', preset='ordered')
    model = load_openai()
    eager = FromPCM(model)
    graph = GraphFront(model, decoder=opts.decoder)
    doc['decoder'] = opts.decoder
    doc['graph'] = graph.diagnostics
    inputs = {c['id']: (path, load_pcm(path)) for c, path in clips('debug')}
    expected = doc['gates'] = {}
    ptrs = []
    for key in [*inputs, next(iter(inputs))]:
        path, pcm = inputs[key]
        result = gate(eager, graph, key, pcm)
        if expected.setdefault(key, result) != result:
            raise AssertionError('stale audio: ' + key)
        p = graph._prepared
        ptrs.append([t.data_ptr() for t in (p.state.self_kv, p.state.native_cross, p.raw, p.workspace.scratch)])
    if not all(p == ptrs[0] and len(set(p)) == 4 for p in ptrs):
        raise AssertionError('reallocated or aliased storage')
    doc['input_hashes'] = {key: sha(path) for key, (path, _) in inputs.items()}
    print('verified prefill, K/V, raw logits, greedy IDs and return to first clip', flush=True)
    doc['cases'] = {}
    for j, (key, (path, pcm)) in enumerate(inputs.items()):
        cases = doc['cases'][key] = []
        for i in range(opts.pairs):
            arms = [('graph', graph), ('eager', eager)]
            if (j+i) % 2:
                arms.reverse()
            for label, engine in arms:
                torch.cuda.synchronize()
                t = perf_counter_ns()
                row = engine.transcribe(pcm, mode=opts.decoder if label == 'graph' else 'full')
                torch.cuda.synchronize()
                wall = (perf_counter_ns()-t)/1e6
                if any(row[k] != v for k, v in expected[key].items()):
                    raise AssertionError('timed output changed')
                cases.append(dict(pair=i, arm=label, pcm_ms=wall))
        summary = {name: median(r['pcm_ms'] for r in cases if r['arm'] == name) for name in ('graph','eager')}
        print(key, summary, flush=True)
    phases = Phases()
    graph.transcribe(next(iter(inputs.values()))[1], mode=graph.decoder, phases=phases)
    doc.update(profile=phases.report(), torch_peak_bytes=torch.cuda.max_memory_allocated(),
               device_used_bytes=torch.cuda.mem_get_info()[1]-torch.cuda.mem_get_info()[0])
    if doc['device_used_bytes'] > 30*2**30:
        raise MemoryError('development ceiling')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path)
    p.add_argument('--decoder', choices=('full','graph32'), default='full')
    p.add_argument('--pairs', type=int, choices=(1,12), default=12)
    a = p.parse_args()
    if a.out.exists():
        raise FileExistsError(a.out)
    doc = dict(scope='same model, in-process PCM diagnostic, not isolated production timing',
               pilot=a.pairs == 1, status='INCOMPLETE', driver_sha256=sha(Path(__file__)))
    try:
        run(doc, a)
        doc['status'] = 'PASS'
    except BaseException as e:
        doc.update(status='FAIL', error=repr(e))
        raise
    finally:
        write_json(a.out, doc)
