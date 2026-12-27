"""Inspect the active release or development build; no device imports at discovery."""
import argparse
import importlib.metadata as metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess
import sys
import sysconfig
from time import perf_counter

from .contract import DATA, MODELS, ROOT, clips, read_json, resident_grid, revision, sha

GPU = read_json(ROOT / 'manifests/gpu.json')
LOCK = ROOT / 'manifests/gpu.lock'
DEVICES = {'release': GPU['device'], 'development': 'NVIDIA RTX PRO 6000 Blackwell Server Edition'}


def check_plan(plan, *, role='release', preset='portable'):
    """Validate the production shape's loaded specialization, not a requested label."""
    if preset not in ('portable', 'ordered') or role not in DEVICES:
        raise ValueError('unknown preset or role')
    ordered = preset == 'ordered'
    factor = 3 if ordered else 1
    expected = dict(name=DEVICES[role], binary_version=120, cooperative=True, warp_size=32,
                    threads=256, value_tile=32, load_bits=128 if ordered else 32,
                    grid_factor=factor, clock_probe=False, dynamic_shared_bytes=0,
                    unroll=4, v_unroll=1, keys4=False, local_self=False, striped_input=False,
                    split_v=False, down_lookahead=False, no_allocate=False, prefetch=False,
                    norm_early=ordered, paired_down=ordered, fused_probabilities=ordered,
                    values8=ordered, key_tile=ordered, local_norm=ordered, striped=ordered)
    if plan.get('trial_balance_up', False) is not False:
        raise ValueError('trial MLP mapping is not a qualified preset')
    for key, want in expected.items():
        got = plan.get(key)
        if type(got) is not type(want) or got != want:
            raise ValueError(f'wrong {preset} plan: {key}={got!r}, expected {want!r}')
    if plan.get('compute_capability') not in ((12, 0), [12, 0]):
        raise ValueError('expected compute capability 12.0')
    if any(type(plan.get(k)) is not int for k in ('sm_count', 'active_per_sm', 'grid')):
        raise ValueError('incomplete occupancy report')
    resident_grid(plan['sm_count'], plan['active_per_sm'], plan['grid'])
    if plan['grid'] != factor * plan['sm_count']:
        raise ValueError(f'expected exactly {factor} CTA(s) per SM')


def check_settings(env, *, role='release', preset='portable'):
    if preset not in ('portable', 'ordered') or role not in DEVICES:
        raise ValueError('unknown preset or role')
    if env.get('WMK_PRESET') != preset or env.get('WMK_ROLE', 'release') != role:
        raise ValueError(f'export WMK_PRESET={preset} WMK_ROLE={role} before build and launch')
    overrides = ('TRIAL THREADS TILE BITS GRID_FACTOR CLOCKS UNROLL V_UNROLL LOCAL_NORM '
                 'STRIPES KEY_TILE NO_ALLOC HINT VALUES8 KEYS4 FUSED_PROBS DOWN_LOOKAHEAD '
                 'VECTOR_X SPLIT_V PAIR_DOWN NORM_EARLY LOCAL_SELF BALANCE_UP').split()
    for key in [f'WMK_{name}' for name in overrides] + ['NVCC_PREPEND_FLAGS', 'NVCC_APPEND_FLAGS']:
        if env.get(key):
            raise ValueError(f'unset {key}; use the unmodified {preset} preset')


def checked_extension(root, loaded):
    """Match the module in use to build.sh's current, non-trial output and digest."""
    link = root / '.build/current'
    build = link.resolve(strict=True)
    if (not link.is_symlink() or link.readlink() != build or build.parent != link.parent
            or not build.name.startswith('release.')):
        raise ValueError('expected scripts/build.sh output, not a trial alias')
    path = build / ('_wmk' + sysconfig.get_config_var('EXT_SUFFIX'))
    if path.is_symlink() or Path(loaded) not in (path, link / path.name):
        raise ValueError(f'loaded {loaded}, expected {path}')
    digest = sha(path)
    if (build / 'sha256').read_text().strip() != f'{digest}  {path}':
        raise ValueError(f'binary or path differs from build receipt: {path}')
    return str(path), digest


def client_info():
    path = Path(os.environ.get('WMK_DATA', ''))
    if not path.is_absolute() or path.resolve() != DATA:
        raise ValueError('set an absolute WMK_DATA before import')
    from . import endpoint, transcriber
    if not callable(transcriber.Transcriber.transcribe_file) or not callable(endpoint.EndpointSession.accept_audio):
        raise RuntimeError('resident or endpointed client unavailable')
    return dict(root=str(ROOT), client=transcriber.__file__, endpoint=endpoint.__file__, python=platform.python_version(),
                revision=revision(), data=str(DATA), lock_sha256=sha(LOCK),
                manifest_sha256=sha(ROOT / 'manifests/models.json'))


def ct2_library(root, env):
    """Check setup's search order for CT2's separate cuBLAS 12 before inference."""
    libraries = (root / '.build/libs').read_text().strip().split(':')
    if not all(libraries) or env.get('LD_LIBRARY_PATH', '').split(':')[:len(libraries)] != libraries:
        raise ValueError('missing or reordered library path; use scripts/dist-python.sh')
    for directory in libraries:
        path = Path(directory) / 'libcublas.so.12'
        if path.is_absolute() and path.is_file():
            return str(path.resolve())
    raise ValueError('missing CT2 cuBLAS 12; repeat scripts/setup.sh gpu in a fresh extraction')


def check_host(role, device, driver):
    if role not in DEVICES:
        raise ValueError('unknown device role')
    if device != DEVICES[role] or not re.fullmatch(re.escape(device) + r', \d+\.\d+(?:\.\d+)?', driver):
        raise ValueError(f'expected exactly one {DEVICES[role]}; torch: {device}, nvidia-smi: {driver}')
    if role == 'release' and driver.split(', ')[1] != GPU['linux_release_driver']:
        raise ValueError(f'expected release driver {GPU["linux_release_driver"]}; got {driver}')


def diagnose(*, role='release', preset='portable'):
    """Preflight the requested build. Model loaders verify checkpoint bytes separately."""
    check_settings(os.environ, role=role, preset=preset)
    if (platform.system(), platform.machine(), sys.version_info[:2]) != ('Linux', 'x86_64', (3, 12)):
        raise RuntimeError(f'requires Linux x86_64, Python 3.12 and one {DEVICES[role]}')
    if Path(sys.prefix).resolve() != (ROOT / '.venv').resolve():
        raise RuntimeError('use scripts/setup.sh gpu and scripts/dist-python.sh')
    info = client_info()
    info['ct2_cublas_search_result'] = ct2_library(ROOT, os.environ)
    if not re.fullmatch('[0-9a-f]{40}', info['revision']):
        raise ValueError('missing source commit')
    import torch
    from .environment import configure, check_apis, run
    math = configure()
    device = torch.cuda.get_device_name()
    driver = run('nvidia-smi', '--query-gpu=name,driver_version', '--format=csv,noheader')
    check_host(role, device, driver)
    nvcc, nsys = run('nvcc', '--version'), run('nsys', '--version')
    if (f"V{GPU['nvcc']}" not in nvcc or GPU['nsight_systems'] not in nsys
            or str(torch.__version__) != GPU['torch'] + '+cu132' or torch.version.cuda != GPU['cuda']
            or (torch.backends.cudnn.version() or 0) // 10000 != GPU['cudnn_major']):
        raise RuntimeError('wrong toolchain; compare nvcc, nsys, torch, CUDA and cuDNN with manifests/gpu.json')
    for line in LOCK.read_text().splitlines():
        name, version = line.split('==')
        if metadata.version(name) != version:
            raise RuntimeError(f'expected {line}; repeat scripts/setup.sh gpu in a fresh extraction')
    check_apis()
    sources = read_json(ROOT / 'manifests/source-hashes.json')
    for name, expected in sources.items():
        package, file = name.split('/')
        if sha(Path(sys.modules[package].__file__).with_name(file)) != expected:
            raise RuntimeError(f'installed source changed: {name}')
    from .runtime import LARGE, Weights, _wmk
    extension, digest = checked_extension(ROOT, _wmk.__file__)
    plan = Weights.plan_for(LARGE).attributes()
    check_plan(plan, role=role, preset=preset)
    if plan['sm_count'] != torch.cuda.get_device_properties(0).multi_processor_count:
        raise RuntimeError('torch and loaded decoder disagree on SM count')
    return dict(**info, role=role, device=device, visible_gpus=torch.cuda.device_count(), driver=driver,
                compute_capability=list(torch.cuda.get_device_capability()),
                torch=str(torch.__version__), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                nvcc=nvcc, nsys=nsys, preset=preset, plan=plan, math=math, sources=sources,
                build_flags=dict(WMK_GRID_FACTOR=plan['grid_factor'], WMK_CLOCKS=plan['clock_probe'],
                                 WMK_THREADS=plan['threads'], WMK_TILE=plan['value_tile'], WMK_STRIPES=plan['striped']),
                extension=extension, binary_sha256=digest, build_script_sha256=sha(ROOT / 'scripts/build.sh'),
                model_revisions={k: v['revision'] for k, v in MODELS.items()})


def first_transcript(encoder, start):
    import torch
    from .audio import load_pcm
    from .endpoint import EndpointSession
    from .transcriber import Transcriber
    row, path = next(clips('debug'))
    torch.cuda.reset_peak_memory_stats()
    before = perf_counter()
    engine = Transcriber(encoder=encoder)
    torch.cuda.synchronize()
    ready = perf_counter()
    text = engine.transcribe_file(path)
    torch.cuda.synchronize()
    first = perf_counter()
    samples = load_pcm(path)
    if (len(samples) != row['samples'] or engine.transcribe(samples) != text
            or re.findall(r'\w+', text.upper()) != row['text'].split()):
        raise RuntimeError(f'debug file/PCM or reference mismatch: {text!r}')
    session = EndpointSession(engine)
    try:
        for i in range(0, len(samples), 320):
            session.accept_audio(samples[i:i+320])
        result = session.finish().result
    finally:
        session.close()
    if (result.text != text or result.stop_reason != 'eot' or result.backend != encoder
            or result.truncated or result.mode != 'full'):
        raise RuntimeError(f'endpointed result failed: {result}')
    torch.cuda.synchronize()
    free, total = torch.cuda.mem_get_info()
    return dict(encoder=encoder, clip=row['id'], clip_sha256=row['sha256'], text=text, pcm_equal=True,
                endpoint_equal=True, stop_reason=result.stop_reason, decisions=result.decisions,
                load_verify_ms=1000 * (ready - before), first_file_ms=1000 * (first - ready),
                doctor_to_first_text_ms=1000 * (first - start),
                peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_torch_reserved_bytes=torch.cuda.max_memory_reserved(),
                device_used_after_checks_bytes=total - free,
                peak_process_rss_bytes=1024 * resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def measured_transcript(encoder, start, device):
    """NVML also sees allocations outside torch, notably the resident CT2 encoder."""
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import pynvml as nv

    stop = Event()

    def sample(gpu):
        peak = count = 0
        while True:
            peak = max(peak, nv.nvmlDeviceGetMemoryInfo(gpu).used)
            count += 1
            if stop.wait(0.01):
                return dict(device_sampled_peak_bytes=peak, device_memory_samples=count)

    nv.nvmlInit()
    try:
        gpu = nv.nvmlDeviceGetHandleByIndex(0)
        if nv.nvmlDeviceGetCount() != 1 or nv.nvmlDeviceGetName(gpu) != device:
            raise RuntimeError('NVML and torch disagree about the selected device')
        with ThreadPoolExecutor(max_workers=1) as worker:
            memory = worker.submit(sample, gpu)
            try:
                report = first_transcript(encoder, start)
            finally:
                stop.set()
            return {**report, **memory.result()}
    finally:
        nv.nvmlShutdown()


def main():
    start = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--role', choices=DEVICES, default='release', help='release: 5090 portable; development: PRO ordered')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--import-only', action='store_true', help='CPU: client and manifests only')
    group.add_argument('--build-only', action='store_true', help='inspect the Linux GPU build before downloading weights')
    group.add_argument('--transcribe', choices=('openai', 'faster-whisper'), help='run public debug speech')
    args = parser.parse_args()
    if args.import_only:
        print(json.dumps(dict(check='import-only', **client_info())))
        return
    from .models import inputs, verified
    info = diagnose(role=args.role, preset='portable' if args.role == 'release' else 'ordered')
    if args.build_only:
        print(json.dumps(dict(check='build-only', **info), indent=2, allow_nan=False))
        return
    files = list(inputs())
    if args.transcribe:
        # The public loaders verify these files during initialization, inside the timer.
        info['transcription'] = measured_transcript(args.transcribe, start, info['device'])
        if args.transcribe == 'openai':
            files = files[:1]
    else:
        for _, path, digest in files:
            verified(path, digest)
    info['verified_sha256'] = {str(path.relative_to(DATA)): h for _, path, h in files}
    print(json.dumps(info, indent=2, allow_nan=False))


if __name__ == '__main__':
    try:
        main()
    except (ImportError, OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
        sys.exit(f'doctor: {exc}; see docs/install.md')
