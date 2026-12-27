"""One-window audio path. Selection is outside the raw decoder-step contract."""
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from time import perf_counter_ns

import torch
import whisper
from whisper.decoding import DecodingTask
from whisper.model import disable_sdpa

from .contract import Decisions, ROOT, SPEC, check_audio, read_json, token_spec
from .audio import load_pcm
from .options import DECODE
from .runtime import LARGE, State, Workspace, Weights, step, _control


def mel_for_file(path, loader=load_pcm):
    # Transcribe slices away the appended STFT region before padding in MEL space.
    return mel_for_pcm(loader(str(path)))


def mel_for_pcm(audio):
    """Use the same STFT boundary and mel padding for file and memory inputs."""
    check_audio(len(audio))
    mel = whisper.log_mel_spectrogram(audio, n_mels=128, padding=480000)
    content_frames = mel.shape[-1] - 3000
    segment = whisper.pad_or_trim(mel[:, :min(content_frames, 3000)], 3000)
    return segment.to('cuda').to(torch.float16)


def items(model):
    for b in model.decoder.blocks:
        yield b.attn.key, b.attn.value, b.cross_attn.key, b.cross_attn.value


def cache_dict(model, self_kv, cross, p):
    cache = {}
    for i, (k, v, ck, cv) in enumerate(items(model)):
        cache[k], cache[v] = self_kv[i, 0, :p][None], self_kv[i, 1, :p][None]
        cache[ck], cache[cv] = cross[i, 0][None], cross[i, 1][None]
    return cache


def canonical(model, cache):
    """Copy the native prefill layout once; no cross projection is run twice."""
    layers = list(items(model))
    cross = torch.stack([cache[m][0] for row in layers for m in row[2:]]).view(32, 2, 1500, 1280)
    own = torch.empty((32,2,448,1280), device='cuda', dtype=torch.float16)
    # Future rows are not read. Explicit zeroing is only used in guard tests.
    for l,(k,v,_,_) in enumerate(layers):
        own[l,0,:4].copy_(cache[k][0])
        own[l,1,:4].copy_(cache[v][0])
    cache.update(cache_dict(model, own, cross, 4))
    return own, cross


class Phases:
    """Optional diagnostic events, never enabled on primary timed passes."""
    def __init__(self):
        self.events = []

    @contextmanager
    def mark(self, name):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        t = perf_counter_ns()
        yield
        elapsed = (perf_counter_ns()-t)/1e6
        b.record()
        self.events.append((name, a, b, elapsed))

    def report(self):
        torch.cuda.synchronize()
        return [dict(phase=n, stream_ms=a.elapsed_time(b), host_ms=t) for n,a,b,t in self.events]


def mark(name, trace=False, phases=None):
    if trace:
        return torch.cuda.nvtx.range(name)
    if phases:
        return phases.mark(name)
    return nullcontext()


@dataclass
class Prepared:
    features: torch.Tensor
    cache: dict
    hooks: list
    state: State
    workspace: Workspace
    raw: torch.Tensor
    scores: torch.Tensor
    token: torch.Tensor

    def close(self):
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()


class Pipeline:
    def __init__(self, model, *, loader=load_pcm):
        self.model = model
        self.loader = loader
        self.task = DecodingTask(model, whisper.DecodingOptions(**DECODE))
        self.tokenizer = self.task.tokenizer
        self.ids = token_spec(self.tokenizer)
        if (self.ids != read_json(ROOT / 'manifests/tokens.json') or self.task.sample_len != 224
                or list(self.task.initial_tokens) != self.ids['prompt']
                or list(self.task._get_suppress_tokens()) != self.ids['always']):
            raise RuntimeError('installed tokenizer, filters or selection limit drifted')
        self.prompt = torch.tensor([self.ids['prompt']], device='cuda', dtype=torch.long)
        self.masks = tuple(torch.tensor(self.ids[k], device='cuda', dtype=torch.long)
                           for k in ('always', 'first_only'))
        self.weights = Weights(self.model.decoder.state_dict())

    def _features(self, path, phases):
        with mark('audio', phases=phases):
            mel = mel_for_file(path, self.loader)
        with mark('encoder', phases=phases):
            return self.model.encoder(mel[None])

    def prepare(self, path, *, trace=False, phases=None, prefill_context=None):
        features = self._features(path,phases)
        with mark('prefill', trace, phases), (prefill_context or nullcontext()):
            cache, hooks = self.model.install_kv_cache_hooks()
            try:
                raw = self.model.decoder(self.prompt, features, kv_cache=cache)[0, -1]
                with mark('cache_setup', phases=phases):
                    own, cross = canonical(self.model, cache)
                    return Prepared(features, cache, hooks, State(self.weights, own, cross),
                                    Workspace.allocate(), raw, torch.empty_like(raw),
                                    torch.empty(1, dtype=torch.long, device='cuda'))
            except BaseException:
                for hook in hooks:
                    hook.remove()
                raise

    def filter(self, raw, scores, initial):
        scores.copy_(raw)
        scores.index_fill_(0, self.masks[0], -torch.inf)
        if initial:
            scores.index_fill_(0, self.masks[1], -torch.inf)

    def check_decision(self, raw, history):
        """Golden path: compare all filtered scores, not just the winner."""
        native = raw[None].clone()
        tokens = torch.tensor([history], dtype=torch.long, device='cuda')
        for rule in self.task.logit_filters:
            rule.apply(native, tokens)
        scores = torch.empty_like(raw)
        self.filter(raw, scores, len(history) == 4)
        if not torch.equal(scores, native[0]):
            raise AssertionError('OpenAI and resident filter disagree')
        top = native[0].topk(2).values
        return int(scores.argmax().item()), float((top[0] - top[1]).item())

    def transcribe(self, path, mode='full', **kwargs):
        if mode not in ('reference', 'full'):
            raise ValueError('only full and reference are public transcription modes')
        return self._run(path, mode, **kwargs)

    @torch.inference_mode()
    def _run(self, path, mode, *, trace=False, phases=None, manual=False, audit=False):
        if mode not in ('reference', 'layerwise', 'full') and not (
                mode == 'graph32' and hasattr(self, 'graph_step')):
            raise ValueError('unknown decoder; no fallback')
        if trace and (phases or audit):
            raise ValueError('capture and diagnostic instrumentation must be separate')
        log = Decisions(self.ids['eot'])
        margins = []
        with (disable_sdpa() if manual else nullcontext()):
            req = self.prepare(path, trace=trace, phases=phases)
            try:
                if mode != 'reference':
                    req.close()
                raw = req.raw
                for d in range(SPEC['max_decisions']):
                    if audit:
                        expected, margin = self.check_decision(raw, self.ids['prompt'] + log.input_ids)
                        margins.append(margin)
                        if not bool(raw.isfinite().all()):
                            raise FloatingPointError('nonfinite greedy logits')
                    with mark(f'filter:{d}', trace, phases):
                        self.filter(raw, req.scores, d == 0)
                    with mark(f'select:{d}', trace, phases):
                        torch.argmax(req.scores, dim=0, keepdim=True, out=req.token)
                        with mark('stop_wait', phases=phases):
                            chosen = req.token.item()  # one int64 D2H/decision, already needed for EOT
                    if audit and chosen != expected:
                        raise AssertionError('filtered decision mismatch')
                    if not log.select(chosen):
                        break
                    with mark(f'decoder_step:{d}', trace, phases):
                        if mode == 'reference':
                            raw = self.model.decoder(req.token[None], req.features, kv_cache=req.cache)[0,0]
                        elif mode == 'graph32':
                            raw = self.graph_step(req, log.positions[-1])
                        else:
                            invoke = step if mode == 'full' else _control
                            raw = invoke(req.token, log.positions[-1], req.state, req.workspace,
                                         req.raw, trace=trace)
            finally:
                req.close()
        ids = [t for t in log.selected_ids if t != log.eot]
        return dict(**log.log(), text=self.tokenizer.decode(ids).strip(), tokens=len(ids), mode=mode,
                    scalar_stop_checks=len(log.selected_ids), margins=margins,
                    attention='manual' if manual else 'stock', prompt=self.ids['prompt'])
