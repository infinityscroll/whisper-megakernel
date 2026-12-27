"""Private line-oriented worker. One resident model per process; no CUDA imports on discovery."""
import ctypes
import gc
import hashlib
import importlib.metadata
import os
import sys
from time import perf_counter_ns as clock, sleep

from wmk import models
from wmk.audio import load_pcm
from wmk.contract import MODELS, sha
from wmk.options import FASTER
from .client_plan import DIRECT, ENCODERS, STOCK, TOKENS, application, direct_options, preset, require
from .isolated import emit


def pcm_digest(pcm):
    return hashlib.sha256(memoryview(pcm).cast('B')).hexdigest()


def stock(fw, audio):
    generator, info = fw.transcribe(audio, **dict(FASTER, suppress_tokens=[-1]))
    segments = list(generator)  # lazy work, joining and token collection all belong in the timer
    return ''.join(s.text for s in segments), [i for s in segments for i in s.tokens], info


def check_stock(info):
    o = info.transcription_options
    require(info.language == 'en' and tuple(o.temperatures) == (0.,)
            and sorted(o.suppress_tokens) == TOKENS['always'] and o.max_new_tokens is None and
            all(getattr(o, k) == FASTER[k] for k in (
                'beam_size', 'best_of', 'patience', 'log_prob_threshold', 'no_speech_threshold',
                'compression_ratio_threshold', 'suppress_blank', 'without_timestamps',
                'word_timestamps', 'condition_on_previous_text')), 'stock decoding policy drift')


def cuda_sync():
    # Same device-wide boundary as isolated.py without importing torch into the CT2 controls.
    rt = ctypes.CDLL('libcudart.so.13')
    require(rt.cudaSetDevice(0) == 0, 'CUDA device 0')

    def sync():
        require(rt.cudaDeviceSynchronize() == 0, 'CUDA synchronize failed')
    return sync


def external(name, meta):
    from faster_whisper.audio import pad_or_trim
    from faster_whisper.tokenizer import Tokenizer

    for key in ('faster-whisper', 'ctranslate2'):
        require(importlib.metadata.version(key) == MODELS[key]['version'], f'wrong {key} version')
    sync = cuda_sync()
    fw = models.load_faster()
    tokenizer = Tokenizer(fw.hf_tokenizer, fw.model.is_multilingual, task='transcribe', language='en')
    prompt = fw.get_prompt(tokenizer, [], without_timestamps=True)
    require(prompt == TOKENS['prompt'] and fw.model.compute_type == 'float16', 'CT2 prompt or precision')
    options = direct_options(fw.max_length)
    meta.update(prompt=prompt, compute_type=fw.model.compute_type, max_length=fw.max_length,
                options=FASTER if name == STOCK else options)

    def infer(audio):
        if name == STOCK:
            return stock(fw, audio)
        if isinstance(audio, str):  # CT2 has no file API. Include the shared file reader.
            audio = load_pcm(audio)
        # Mirror wmk.ct2.encode_pcm without importing the torch-based bridge into this worker.
        features = fw.feature_extractor(audio)
        length = min(fw.feature_extractor.nb_max_frames, features.shape[-1] - 1)
        storage = fw.encode(pad_or_trim(features[:, :length]))
        generated = fw.model.generate(storage, [prompt], **options)[0]
        ids = list(generated.sequences_ids[0])
        return tokenizer.decode(ids).strip(), ids, None
    return infer, sync


def initialize(name):
    start = clock()
    meta = dict(mode=name, graph_capture_ms=None)
    # Time the actual mandatory digest scans once, not a redundant pre-scan of warm files.
    verified, scans = models.verified, []

    def measured(path, digest):
        t = clock()
        output = verified(path, digest)
        scans.append(dict(file=path.name, sha256=digest, ms=(clock() - t) / 1e6))
        return output

    models.verified = measured
    try:
        if name in ENCODERS:
            import torch
            from wmk.doctor import check_plan
            from wmk.environment import identity
            from wmk.runtime import LARGE, Weights
            from wmk.transcriber import Transcriber
            # Full doctor runs in a disposable process: it imports BOTH packages.
            selected = os.environ.get('WMK_CLIENT_PLAN', 'plain')
            frontend, decoder = application(name, selected)
            engine = Transcriber(encoder=ENCODERS[name], frontend=frontend, decoder=decoder)
            plan = Weights.plan_for(LARGE).attributes()
            base = identity()
            build = preset(base['role'])
            check_plan(plan, role=base['role'], preset=build)
            graph = engine.graph_info
            capture_ms = (sum(s['capture_first_replay_ms'] for s in graph['stages'].values()) +
                          graph.get('decoder_capture_ms', 0.)) if graph else 0.
            meta.update(build=dict(**base, plan=plan, preset=build), graph_capture_ms=capture_ms,
                        frontend=frontend, decoder=decoder, graphs=graph)
            sync = torch.cuda.synchronize
        else:
            require(name in (STOCK, DIRECT), 'unknown engine')
            engine, sync = external(name, meta)
        sync()
    finally:
        models.verified = verified
    elapsed = (clock() - start) / 1e6
    expected = list(models.inputs())
    if name == 'wmk-openai':
        expected = expected[:1]
    elif name not in ENCODERS:
        expected = expected[1:]
    require(sorted(s['sha256'] for s in scans) == sorted(d for _, _, d in expected), 'missing model verification')
    meta.update(init_ms=elapsed, digest_scans=scans, init_excluding_checksums_ms=elapsed - sum(s['ms'] for s in scans),
                modules={m: m in sys.modules for m in ('torch', 'whisper', 'ctranslate2', 'faster_whisper')},
                gc_tracked_after_load=len(gc.get_objects()))
    return engine, sync, meta


def client_fields(r):
    ids = list(r.selected_ids)
    return dict(text=r.text, selected_ids=ids, output_ids=ids[:-1] if r.stop_reason == 'eot' else ids,
                stop_reason=r.stop_reason, decisions=r.decisions, steps=r.steps, truncated=r.truncated,
                cap=r.cap, mode=r.mode, frontend=r.frontend, backend=r.backend, prompt=list(r.prompt), timings_ms=r.timings_ms)


def invoke(name, engine, sync, request):
    """Fresh request. No shared mutable PCM, features, KV or transcript across calls."""
    path = request['path']
    scope = request['scope']
    profile = request['stage'] == 'profile'
    data = path
    session = None
    if scope != 'file':
        data = load_pcm(path)
        require(pcm_digest(data) == request['pcm_sha256'], 'unequal PCM')
    if scope == 'endpoint':
        from wmk.endpoint import EndpointSession
        session = EndpointSession(engine)
        # Accelerated prefix only. On aligned files, replay the real tail from the
        # last annotated word, releasing no subsequent packet before it is due.
        marker = request.get('last_end_sample')
        marker_ns = None
        for offset in range(0, len(data), 320):
            end = min(offset + 320, len(data))
            if marker is not None and end >= marker:
                if marker_ns is None:
                    marker_ns = clock()
                due = marker_ns + (end - marker) * 62500
                while (remaining := due - clock()) > 0:
                    sleep(remaining / 1e9)
            session.accept_audio(data[offset:end], sample_rate=16000)
    if name in ENCODERS:
        import torch
        torch.cuda.reset_peak_memory_stats()
    sync()
    start = clock()
    if session is not None:
        endpoint = session.finish(speech_end_ns=marker_ns)
        result = endpoint.result
    elif name not in ENCODERS:
        text, ids, info = engine(data)
    elif scope == 'file':
        result = engine.transcribe_file_result(data, profile=profile)
    else:
        result = engine.transcribe_result(data, sample_rate=16000)
    sync()
    end = clock()
    record = dict(mode=name, start_ns=start, end_ns=end, latency_ms=(end - start) / 1e6)
    if name in ENCODERS:
        record.update(output=client_fields(result), torch_peak_mib=torch.cuda.max_memory_allocated() / 2**20)
        require(bool(result.phases) == profile, 'unexpected or missing phase instrumentation')
        if profile:
            record['phases'] = result.phases
        if session is not None:
            require(endpoint.samples == len(data), 'dropped endpoint audio')
            record['endpoint'] = dict(endpoint_ns=endpoint.endpoint_ns, final_ns=endpoint.final_ns,
                                      speech_end_ns=endpoint.speech_end_ns, receipt_ns=end)
            session.close()
        if request['stage'] == 'cold':
            # Additional debug parity checks, not charged to any inference measurement.
            record['string_file'] = engine.transcribe_file(path)
            record['string_pcm'] = engine.transcribe(load_pcm(path), sample_rate=16000)
            sync()
    else:
        if name == STOCK:
            check_stock(info)
        record['output'] = dict(text=text, output_ids=ids, selected_ids=None, decisions=None,
                                steps=None, stop_reason='unobservable', truncated=None)
    if scope != 'file':
        require(pcm_digest(data) == request['pcm_sha256'], 'mutated request buffer')
        record['pcm_sha256'] = request['pcm_sha256']
    return record


def worker(name):
    import json
    engine, sync, meta = initialize(name)
    emit(meta)
    for line in sys.stdin:
        req = json.loads(line)
        require(name == req['mode'] and sha(req['path']) == req['clip_sha256'], 'wrong worker or file')
        emit(invoke(name, engine, sync, req))


if __name__ == '__main__':
    try:
        worker(sys.argv[1])
    except Exception as exc:
        emit(dict(mode=sys.argv[1], error=f'{type(exc).__name__}: {exc}'))
        raise
