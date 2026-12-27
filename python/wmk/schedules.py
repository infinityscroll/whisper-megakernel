"""Opt-in cached-step controls. No application dispatch, CUDA initialization or fallback."""
from collections import Counter
from copy import copy
import ctypes as ct
from threading import get_ident
from time import perf_counter_ns

from .contract import Decisions, SPEC


MODES = ('full', 'group8', 'layerwise', 'graph32')
GROUPS = tuple((i, 8) for i in range(0, 32, 8))


def greedy(eot, select, step, *, limit=SPEC['max_decisions']):
    """select(d) writes the device token and returns its host ID; only consume live IDs."""
    log = Decisions(eot, limit)
    while log.select(select(len(log.selected_ids))):
        step(log.positions[-1])
    return log.log()


def grouped(token, p, state, workspace, out, *, trace=False):
    if state.weights.shape.layers != 32:
        raise ValueError('group8 requires 32 layers')
    for first, count in GROUPS:
        state._range(token, p, workspace, out, first=first, count=count, trace=trace)
    return out


def graph_kinds(graph):
    """Inspect the retained graph, not the launch counter in the Python loop."""
    rt = ct.CDLL('libcudart.so.13')
    get_nodes = rt.cudaGraphGetNodes
    get_nodes.argtypes = (ct.c_void_p, ct.POINTER(ct.c_void_p), ct.POINTER(ct.c_size_t))
    get_type = rt.cudaGraphNodeGetType
    get_type.argtypes = (ct.c_void_p, ct.POINTER(ct.c_int))
    handle = graph.raw_cuda_graph()
    n = ct.c_size_t()
    if not handle or get_nodes(handle, None, ct.byref(n)) or not 0 < n.value <= 65536:
        raise RuntimeError(f'invalid captured node count: {n.value}')
    nodes = (ct.c_void_p * n.value)()
    if get_nodes(handle, nodes, ct.byref(n)) or n.value != len(nodes):
        raise RuntimeError('unable to enumerate captured nodes')
    kind = ct.c_int()
    kinds = Counter()
    for node in nodes:
        if get_type(node, ct.byref(kind)) or kind.value not in (0, 1, 2):
            raise RuntimeError('unknown or nested graph node')
        kinds[('kernel', 'memcpy', 'memset')[kind.value]] += 1
    return dict(kinds)


def kernel_count(graph):
    kinds = graph_kinds(graph)
    if kinds != {'kernel': 32}:
        raise RuntimeError(f'expected exactly 32 kernel nodes, found {kinds}')
    return kinds['kernel']


class Slot:
    """One serial, private benchmark workspace shared by the four schedules.

    Allocate, warm, capture, stage and execute on one non-default stream. Graphs
    hold raw addresses, not tensor references. Keep those tensors alive and
    reject rebinding. The caller synchronizes before disposing of this slot.
    """
    def __init__(self, weights, *, observe=False):
        import torch
        from .runtime import State, Workspace, _control, step

        s = weights.shape
        if s.layers != 32 or weights.plan.attributes()['clock_probe']:
            raise ValueError('need an uninstrumented 32-layer plan')
        self.stream = torch.cuda.current_stream()
        self.thread = get_ident()
        if self.stream == torch.cuda.default_stream():
            raise RuntimeError('controls require a dedicated side stream')
        self._cuda = torch.cuda
        self._direct = {'full': step, 'group8': grouped, 'layerwise': _control}
        self._guards = []

        def guarded(n, dtype):
            buf = torch.full((n + 128,), -17, device='cuda', dtype=dtype)
            self._guards.extend((buf[:64], buf[-64:]))
            return buf[64:-64]

        own = guarded(2*s.layers*s.capacity*s.width, torch.half).view(s.layers, 2, s.capacity, s.width)
        cross = torch.zeros((s.layers, 2, s.audio, s.width), device='cuda', dtype=torch.half)
        self.state = State(weights, own, cross)
        self.workspace = Workspace.allocate(s, capture=observe)
        self.raw = guarded(s.vocab, torch.float32)
        self.scores = torch.empty_like(self.raw)
        self.token = torch.zeros(1, dtype=torch.long, device='cuda')
        self._owner = weights
        self._plan = weights.plan
        self._storage = self._tensors()
        self._layout = self._fingerprint()
        self._graphs = {}
        self.replays = {}
        self._ready = False

    def _tensors(self):
        w = self.workspace
        return (*self.state.weights.params, self.state.self_kv, self.state.native_cross,
                w.hidden, w.scratch, self.raw, self.scores, self.token,
                *((w.capture,) if w.capture is not None else ()))

    def _fingerprint(self):
        return tuple((id(t), t.data_ptr(), t.shape, t.stride(), t.dtype, t.device) for t in self._tensors())

    def _check(self):
        if (self.thread != get_ident() or self.stream != self._cuda.current_stream()
                or self._cuda.is_current_stream_capturing()):
            raise RuntimeError('wrong thread, stream or nested capture')
        if (self.state.weights is not self._owner or self._owner.plan is not self._plan
                or self._fingerprint() != self._layout):
            raise RuntimeError('changed decoder storage')

    def check_guards(self):
        if any(not bool((g == -17).all()) for g in self._guards):
            raise AssertionError('self KV or raw logit guard changed')

    def capture(self, positions):
        """Static integer p is passed by value in Args. Capture once per declared p."""
        self._check()
        positions = tuple(positions)
        if (self._ready or self._graphs or not positions or len(set(positions)) != len(positions)
                or any(type(p) is not int or not 4 <= p < self._owner.shape.capacity for p in positions)):
            raise ValueError('capture a fresh slot at unique legal positions')
        layerwise = self._direct['layerwise']
        self.stream.synchronize()
        t0 = perf_counter_ns()
        # Warm the same specialization using synthetic zeros. No request is live.
        self.state.self_kv.zero_()
        for _ in range(3):
            layerwise(self.token, 4, copy(self.state), self.workspace, self.raw)
        self.stream.synchronize()
        t1 = perf_counter_ns()
        counts = {}
        for p in positions:
            # The binding advances the Python cursor even during recording. Only
            # this shadow advances; it shares ALL storage, including packed V.
            shadow = copy(self.state)
            shadow.position = p
            graph = self._cuda.CUDAGraph(keep_graph=True)
            graph.capture_begin()
            try:
                layerwise(self.token, p, shadow, self.workspace, self.raw)
            finally:
                graph.capture_end()
            counts[p] = kernel_count(graph)
            self._graphs[p] = graph
            self.replays[p] = 0
        t2 = perf_counter_ns()
        for graph in self._graphs.values():
            graph.instantiate()
        self.stream.synchronize()
        return dict(warmup_ms=(t1-t0)/1e6, capture_and_inspect_ms=(t2-t1)/1e6,
                    instantiate_ms=(perf_counter_ns()-t2)/1e6, nodes_by_position=counts)

    def restore(self, source, *, raw=None, token=None, poison=False):
        """Copy only live self rows, all native cross rows and the decision seed."""
        self._check()
        self._ready = False
        s = self.state
        p = source.position
        if (source.weights is not self._owner or source.first_layer or s.first_layer
                or type(p) is not int or not 4 <= p < self._owner.shape.capacity
                or (raw is None) == (token is None)
                or (token is not None and (type(token) is not int or not 0 <= token < self._owner.shape.vocab))):
            raise ValueError('invalid prefill or replay seed')
        prior = source.self_kv[:, :, :p]
        copies = [(prior, s.self_kv[:, :, :p]), (source.native_cross, s.native_cross)]
        if raw is not None:
            copies.append((raw, self.raw))
        for src, dst in copies:
            if (src.dtype != dst.dtype or src.device != dst.device or src.shape != dst.shape
                    or src.untyped_storage().data_ptr() == dst.untyped_storage().data_ptr()):
                raise ValueError('aliased or incompatible prefill storage')
        if poison:
            s.self_kv.fill_(float('nan'))
        s.self_kv[:, :, :p].copy_(prior)
        s.native_cross.copy_(source.native_cross)
        if self._owner.values8:
            # Only native_cross goes into Args. Retain the canonical source for
            # inspection, not a redundant second 246 MB D2D staging copy.
            s.cross_kv = source.cross_kv
        if raw is None:
            self.token.fill_(token)
        else:
            self.raw.copy_(raw)
        s.position = p
        self._ready = True

    def invoke(self, mode, p, *, trace=False):
        self._check()
        s = self.state
        if (not self._ready or type(p) is not int or p != s.position or s.first_layer
                or not 4 <= p < self._owner.shape.capacity or mode not in MODES):
            raise ValueError('invalid schedule, position or layer boundary')
        self._ready = False  # on submission failure the whole request is invalid
        if mode == 'graph32':
            if p not in self._graphs:
                raise ValueError(f'no graph for absolute position {p}')
            self._graphs[p].replay()
            self.replays[p] += 1
            s.position += 1
        else:
            self._direct[mode](self.token, p, s, self.workspace, self.raw, trace=trace)
        if s.position != p + 1 or s.first_layer:
            raise RuntimeError('incomplete layer schedule')
        self._ready = True
        return self.raw
