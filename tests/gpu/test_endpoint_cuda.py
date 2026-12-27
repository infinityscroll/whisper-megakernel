"""Opt in explicitly after GPU qualification, debug audio and both checkpoints.

A missing model, unsupported device or missing extension is an error, not a skip.
"""
import numpy as np
import pytest

from wmk.audio import load_pcm
from wmk.contract import ROOT, clips, read_json
from wmk.endpoint import EndpointSession
from wmk.transcriber import Transcriber


@pytest.mark.parametrize('encoder,frontend,decoder', [
    ('openai', 'eager', 'full'), ('faster-whisper', 'eager', 'full'), ('openai','short','full'),
    ('openai', 'graph', 'full'), ('openai', 'graph', 'graph32')])
def test_real_client_termination_and_parity(encoder, frontend, decoder, monkeypatch):
    import torch
    from wmk import inference

    tokens = read_json(ROOT / 'manifests/tokens.json')
    _, path = next(clips('debug'))
    pcm = load_pcm(path)
    from wmk.graph_front import GraphFront
    engine = Transcriber(encoder=encoder, frontend=frontend, decoder=decoder)
    step = inference.step
    implementation = GraphFront if frontend == 'graph' else inference.Pipeline
    prepare = implementation.prepare
    positions, projections = [], []

    def counted(token, p, *args, **kwargs):
        positions.append(p)
        return step(token, p, *args, **kwargs)

    def observed(self, *args, **kwargs):
        projections[:] = [m for layer in inference.items(self.model) for m in layer]
        assert not any(m._forward_hooks for m in projections)
        return prepare(self, *args, **kwargs)

    if decoder == 'graph32':
        replay = GraphFront.graph_step
        def count_graph(self, req, p):
            positions.append(p)
            return replay(self, req, p)
        monkeypatch.setattr(GraphFront, 'graph_step', count_graph)
        def forbid(*args, **kwargs):
            raise AssertionError('unexpected direct decoder call')
        monkeypatch.setattr(inference, 'step', forbid)
    else:
        monkeypatch.setattr(inference, 'step', counted)
    monkeypatch.setattr(implementation, 'prepare', observed)

    def check(result):
        torch.cuda.synchronize()
        assert result.backend == encoder and result.mode == decoder and result.frontend == frontend
        assert result.prompt == tuple(tokens['prompt']) and result.cap == 224
        assert result.steps == result.decisions - 1
        assert positions == list(range(4, 4 + result.steps))
        assert projections and not any(m._forward_hooks for m in projections)
        positions.clear()
        return result.text, result.selected_ids, result.stop_reason

    natural = engine.transcribe_file_result(path)
    expected = check(natural)
    assert natural.text and natural.stop_reason == 'eot' and not natural.truncated
    assert natural.selected_ids[-1] == tokens['eot']
    profiled = engine.transcribe_result(pcm, profile=True)
    assert check(profiled) == expected
    assert {'audio', 'encoder', 'prefill'} <= {row['phase'] for row in profiled.phases}
    for text in (lambda: engine.transcribe_file(path), lambda: engine.transcribe(pcm)):
        assert text() == natural.text
        check(natural)
    stream = EndpointSession(engine)
    for start in range(0, len(pcm), 317):
        stream.accept_audio(pcm[start:start+317])
    assert positions == []
    final = stream.finish()
    assert check(final.result) == expected
    assert final is stream.finish() and not positions

    # Only selection is synthetic here. Both the encoder and all 223 cached
    # steps still run on the device. Never use these forced rows for quality.
    native_filter = inference.Pipeline.filter
    for eot_at_cap in (False, True):
        def force(self, raw, scores, initial):
            native_filter(self, raw, scores, initial)
            target = tokens['eot'] if eot_at_cap and len(positions) == 223 else 492
            scores.fill_(-torch.inf)
            scores[target] = 0

        with monkeypatch.context() as m:
            m.setattr(inference.Pipeline, 'filter', force)
            stream.reset()
            stream.accept_audio(pcm)
            forced = stream.finish().result
            check(forced)
            assert forced.decisions == 224 and forced.truncated == (not eot_at_cap)
            assert forced.stop_reason == ('eot' if eot_at_cap else 'length')
            assert forced.selected_ids == (492,) * 223 + ((tokens['eot'] if eot_at_cap else 492),)
    stream.close()
    # No claim about silence quality; it must not replay the previous speech turn.
    assert check(engine.transcribe_result(np.zeros_like(pcm))) != expected
    assert check(engine.transcribe_result(pcm)) == expected
    if frontend == 'graph':
        assert engine.graph_info['requests'] == 9
        assert all(row['nodes']['kernel'] > 0 for row in engine.graph_info['stages'].values())
    if decoder == 'graph32':
        assert engine.graph_info['decoder_graphs'] == 223
        assert engine.graph_info['decoder_replays'] >= 446
        assert engine.graph_info['decoder_nodes_per_graph'] == 32
