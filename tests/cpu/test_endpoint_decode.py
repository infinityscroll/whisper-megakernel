"""Exercise the actual client, Pipeline._run and CT2 view checks with synthetic scores.

No CUDA imports or model downloads. These are control-flow checks, not evidence
about device math, CT2 interoperability or elapsed GPU time.
"""
from contextlib import contextmanager
from importlib.util import module_from_spec, spec_from_file_location
import sys
from types import SimpleNamespace as NS
import weakref

import numpy as np
import pytest

from wmk import transcriber
from wmk.contract import ROOT, SPEC, read_json
from wmk.endpoint import EndpointSession


TOKENS = read_json(ROOT / 'manifests/tokens.json')
WORD = 492


class Scores(np.ndarray):
    def copy_(self, raw):
        self[:] = raw

    def index_fill_(self, dim, indices, value):
        assert dim == 0
        self[indices] = value


class Storage:
    __cuda_array_interface__ = {'data': (4096, False)}


@contextmanager
def inference_mode():
    yield


def isolated_module(monkeypatch, name):
    # Load the real implementation against the test-local dependency table.
    spec = spec_from_file_location('wmk.' + name, ROOT / f'python/wmk/{name}.py')
    module = module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def simulation(monkeypatch):
    state = NS(encoder=None, eot_at=None, steps=[], prompts=[], hooks=[], storage=None,
               view=NS(shape=(1, 1500, 1280), dtype=np.float16, data_ptr=lambda: 4096))

    def logits(raw, decision):
        raw.fill(-1)
        raw[TOKENS['always'][0]] = 100  # always suppressed
        raw[WORD] = 1
        if decision == 1:
            raw[220] = 20  # first-only blank and EOT suppression
        if decision == 1 or decision == state.eot_at:
            raw[TOKENS['eot']] = 30
        return raw

    def decoder(prompt, features, kv_cache):
        assert state.hooks and not kv_cache
        state.prompts.append(prompt[0].tolist())
        state.steps.append([])
        if features is state.view:
            assert state.storage() is not None
            state.encoder = 'faster-whisper'
        else:
            assert features.shape == (1, 128, 3000)
            state.encoder = 'openai'
        return logits(np.empty(SPEC['vocab'], np.float32), 1)[None, None]

    def install():
        assert not state.hooks
        hook = NS(remove=lambda: state.hooks.pop())
        state.hooks.append(hook)
        return {}, [hook]

    def step(token, p, cache, workspace, out, *, trace):
        assert token.item() == WORD and not state.hooks and not trace
        if state.encoder == 'faster-whisper':
            assert state.storage() is not None
        state.steps[-1].append(p)
        return logits(out, len(state.steps[-1]) + 1)

    def init(pipeline, model):
        pipeline.model = model
        pipeline.ids = TOKENS
        pipeline.prompt = np.array([TOKENS['prompt']])
        pipeline.masks = TOKENS['always'], TOKENS['first_only']
        pipeline.weights = None
        pipeline.tokenizer = NS(decode=lambda ids: ''.join('W' if t == WORD else '?' for t in ids))

    class Extract:
        nb_max_frames = 3000

        def __call__(self, audio):
            return np.zeros((128, 3))

    def encode(window):
        assert window.shape == (128, 2)
        storage = Storage()
        state.storage = weakref.ref(storage)
        return storage

    def argmax(scores, *, dim, keepdim, out):
        out[0] = np.argmax(scores)

    def event(*, enable_timing):
        return NS(record=lambda: None, elapsed_time=lambda other: 0)

    model = NS(install_kv_cache_hooks=install, decoder=decoder, encoder=lambda mel: mel)
    torch = NS(Tensor=np.ndarray, inference_mode=inference_mode, float16=np.float16,
               long=np.int64, inf=np.inf, argmax=argmax, cuda=NS(synchronize=lambda: None, Event=event),
               as_tensor=lambda storage, device: state.view,
               empty_like=lambda a: np.empty_like(a).view(Scores),
               empty=lambda size, dtype, device: np.empty(size, dtype))
    for name, stub in {
        'torch': torch, 'whisper': NS(), 'whisper.decoding': NS(DecodingTask=None),
        'whisper.model': NS(disable_sdpa=None), 'faster_whisper.audio': NS(pad_or_trim=lambda x: x),
        'wmk.runtime': NS(LARGE=None, State=lambda *args: None, Workspace=NS(allocate=lambda: None),
                          Weights=None, step=step, _control=None),
        'wmk.models': NS(load_openai=lambda: model,
                         load_faster=lambda: NS(feature_extractor=Extract(), encode=encode)),
    }.items():
        monkeypatch.setitem(sys.modules, name, stub)
    pipeline = isolated_module(monkeypatch, 'inference')
    pipeline.Pipeline.__init__ = init
    pipeline.mel_for_pcm = lambda audio: np.zeros((128, 3000))
    pipeline.canonical = lambda model, cache: (None, None)
    state.ct2 = isolated_module(monkeypatch, 'ct2')
    return state


@pytest.mark.parametrize('encoder', ['openai', 'faster-whisper'])
@pytest.mark.parametrize('eot_at', [2, 224, None], ids=['eot', 'eot-at-cap', 'length'])
def test_termination_through_live_and_profiled_file_paths(simulation, monkeypatch, encoder, eot_at):
    simulation.eot_at = eot_at
    engine = transcriber.Transcriber(encoder=encoder)
    stream = EndpointSession(engine)
    pcm = np.ones(321, np.float32)
    stream.accept_audio(pcm[:1])
    stream.accept_audio(pcm[1:])
    assert not simulation.prompts
    result = stream.finish().result
    assert stream.finish().result is result
    assert simulation.encoder == result.backend == encoder and result.mode == 'full'
    assert result.cap == 224 and result.decisions == (eot_at or 224)
    assert result.truncated == (eot_at is None)
    assert result.stop_reason == ('length' if eot_at is None else 'eot')
    words = (eot_at - 1) if eot_at else 224
    assert result.text == 'W' * words and result.phases == []
    assert result.selected_ids == (WORD,) * words + ((TOKENS['eot'],) if eot_at else ())
    assert result.steps == result.decisions - 1
    assert simulation.steps == [list(range(4, 4 + result.steps))]
    assert simulation.prompts == [TOKENS['prompt']] and not simulation.hooks

    simulation.eot_at = 2
    monkeypatch.setattr(transcriber, 'load_pcm', lambda path: pcm)
    second = engine.transcribe_file_result('clip', profile=True)
    assert second.text == 'W' and simulation.steps[-1] == [4]
    assert simulation.prompts == [TOKENS['prompt']] * 2 and not simulation.hooks
    assert [row['phase'] for row in second.phases] == [
        'audio', 'encoder', 'cache_setup', 'prefill', 'filter:0', 'stop_wait', 'select:0',
        'decoder_step:0', 'filter:1', 'stop_wait', 'select:1']


def test_ct2_lifetime_on_failed_decode(simulation, monkeypatch):
    engine = transcriber.Transcriber(encoder='faster-whisper')
    waits = []

    def fail(*args, **kwargs):
        raise RuntimeError('synthetic prefill failure')

    def wait():
        assert simulation.storage() is not None
        waits.append('sync')

    monkeypatch.setattr(sys.modules['wmk.inference'], 'canonical', fail)
    monkeypatch.setattr(sys.modules['torch'].cuda, 'synchronize', wait)
    with pytest.raises(RuntimeError, match='synthetic prefill failure'):
        engine.transcribe_result(np.ones(320, np.float32))
    assert waits == ['sync'] and not simulation.hooks


def test_ct2_rejects_copies_wrong_shapes_and_non_cuda(simulation):
    features = simulation.ct2.FromFeatures(None)._features
    assert features(Storage(), None) is simulation.view
    with pytest.raises(RuntimeError, match='CUDA StorageView'):
        features(object(), None)
    for key, bad in [('data_ptr', lambda: 123), ('dtype', np.float32), ('shape', (1, 1280, 1500))]:
        original = getattr(simulation.view, key)
        setattr(simulation.view, key, bad)
        with pytest.raises(RuntimeError, match='zero-copy'):
            features(Storage(), None)
        setattr(simulation.view, key, original)
