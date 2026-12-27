"""Fixed-size OpenAI encoder and one prompt prefill per request. Opt-in.

Neither graph includes a cached step or greedy selection. Storage is owned by
one serialized client, not by the caller or a global graph pool.
"""
from time import perf_counter_ns

import torch

from .inference import Pipeline, items, mark, mel_for_pcm
from .schedules import graph_kinds


class GraphFront(Pipeline):
    @torch.inference_mode()
    def __init__(self, model):
        super().__init__(model)
        if model.training or torch.cuda.is_current_stream_capturing():
            raise RuntimeError('initialize the graph client outside capture with eval weights')
        self._graphs = {}
        self.diagnostics = {'stages': {}, 'requests': 0}
        self._device = self.prompt.device
        self._static = torch.zeros(1, 128, 3000, dtype=torch.float16, device=self._device)
        side = torch.cuda.Stream(device=self._device)
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            self._encoded = self._capture('encoder', lambda: self.model.encoder(self._static))
            self._prepared = self._capture('prefill', self._prompt)
        side.synchronize()
        if self._prepared.hooks or any(m._forward_hooks for group in items(model) for m in group):
            raise RuntimeError('prefill capture left a hook installed')
        self._prepared.cache.clear()  # reference decoder never runs on this workspace
        self._ready = True

    def _features(self, features, phases):
        # The parent prepare method creates exactly the original cache layout.
        return features

    def _prompt(self):
        req = super().prepare(self._encoded)
        req.close()
        return req

    def _capture(self, name, op):
        start = perf_counter_ns()
        for _ in range(3):
            op()
        stream = torch.cuda.current_stream()
        stream.synchronize()
        warm = perf_counter_ns()
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            out = op()
        nodes = graph_kinds(graph)
        if not nodes.get('kernel'):
            raise RuntimeError('empty graph: ' + name)
        graph.instantiate()
        graph.replay()
        stream.synchronize()
        self._graphs[name] = graph
        self.diagnostics['stages'][name] = dict(nodes=nodes, warm_ms=(warm-start)/1e6,
                                                capture_first_replay_ms=(perf_counter_ns()-warm)/1e6)
        return out

    def prepare(self, audio, *, trace=False, phases=None, prefill_context=None):
        if (not self._ready or trace or prefill_context is not None
                or torch.cuda.current_device() != self._device.index or torch.cuda.is_current_stream_capturing()):
            raise RuntimeError('use a healthy serialized graph client on its original device')
        with mark('audio', phases=phases):
            mel = mel_for_pcm(audio)[None]
        if mel.shape != self._static.shape or mel.dtype != self._static.dtype or mel.device != self._device:
            raise ValueError('graph input must be one 128×3000 FP16 mel')
        with mark('encoder', phases=phases):
            self._static.copy_(mel)
            self._graphs['encoder'].replay()
        with mark('prefill', phases=phases):
            self._graphs['prefill'].replay()
            req = self._prepared
            # Replay writes every prompt K/V and all cross rows. Positions 4+
            # are causally overwritten before use, not blindly zeroed here.
            req.state.position, req.state.first_layer = 4, 0
        self.diagnostics['requests'] += 1
        return req

    def transcribe(self, path, mode='full', **kwargs):
        if mode != 'full' or kwargs.get('manual') or kwargs.get('trace'):
            raise ValueError('graph frontend requires full greedy decoding; no fallback')
        try:
            return super().transcribe(path, mode=mode, **kwargs)
        except BaseException:
            self._ready = False
            torch.cuda.synchronize(self._device)
            raise
