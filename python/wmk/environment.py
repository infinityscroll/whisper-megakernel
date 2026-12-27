"""Preflight the actual installed APIs and record the GPU, tools and math policy."""
import argparse
import importlib.metadata as md
import inspect
import os
import platform
import subprocess
import sys
from pathlib import Path

from .contract import MODELS, ROOT, SPEC, role, revision, sha, write_json


def run(*cmd):
    try:
        return subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=20).strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f'unavailable: {e}'


def require_device():
    import torch
    if platform.system() != 'Linux' or not torch.cuda.is_available():
        raise RuntimeError('requires Linux NVIDIA hardware')
    torch.cuda.init()
    current = role(torch.cuda.get_device_name(), torch.cuda.get_device_capability(), torch.cuda.device_count())
    if os.environ.get('WMK_ROLE',current) != current:
        raise RuntimeError(f'requested role incompatible with {torch.cuda.get_device_name()}')
    return current


def configure():
    import torch
    require_device()
    if (os.environ.get('NVIDIA_TF32_OVERRIDE') == '1' or os.environ.get('TORCH_ALLOW_TF32_CUBLAS_OVERRIDE') == '1'):
        raise RuntimeError('remove TF32 override')
    mm = torch.backends.cuda.matmul
    mm.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    mm.allow_fp16_reduced_precision_reduction = False
    mm.allow_fp16_accumulation = False
    torch.backends.cudnn.benchmark = False
    return dict(tf32=mm.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
                reduced_precision_reduction=mm.allow_fp16_reduced_precision_reduction,
                fp16_accumulation=mm.allow_fp16_accumulation,
                cudnn_benchmark=torch.backends.cudnn.benchmark,
                flash_sdp=torch.backends.cuda.flash_sdp_enabled(),
                mem_efficient_sdp=torch.backends.cuda.mem_efficient_sdp_enabled(),
                math_sdp=torch.backends.cuda.math_sdp_enabled())


def identity():
    import torch
    import _wmk
    return dict(device=torch.cuda.get_device_name(), role=require_device(), visible_gpus=torch.cuda.device_count(),
                compute_capability=list(torch.cuda.get_device_capability()),revision=revision(),binary_sha256=sha(_wmk.__file__))


def check_apis():
    import whisper
    import faster_whisper as fw
    import ctranslate2 as ct2
    from .options import DECODE, TRANSCRIBE, FASTER
    for name, key in [('openai-whisper', 'openai'), ('faster-whisper', 'faster-whisper'),
                      ('ctranslate2', 'ctranslate2')]:
        if md.version(name) != MODELS[key]['version']:
            raise RuntimeError(f'wrong {name} version')
    if whisper._MODELS['large-v3'] != MODELS['openai']['url']:
        raise RuntimeError('OpenAI registry changed')
    whisper.DecodingOptions(**DECODE)
    inspect.signature(whisper.transcribe).bind(None, 'clip', **TRANSCRIBE)
    inspect.signature(fw.WhisperModel.transcribe).bind(None, 'clip', **FASTER)
    if 'float16' not in ct2.get_supported_compute_types('cuda'):
        raise RuntimeError('CTranslate2 float16 unavailable')
    return {f.__qualname__: str(inspect.signature(f)) for f in
            (whisper.DecodingOptions, whisper.transcribe, fw.WhisperModel.transcribe, fw.WhisperModel)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path)
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    import torch
    policy = configure()
    import whisper
    import faster_whisper
    signatures = check_apis()
    # Ensure a compatible PyTorch image actually executes code, not just device discovery.
    x = torch.ones(64, device='cuda', dtype=torch.half)
    if (x @ x).item() != 64:
        raise RuntimeError('torch CUDA smoke failed')
    print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(), 'API and CUDA smoke OK')
    if args.smoke:
        return
    from .runtime import Weights, LARGE, Shape
    from .options import DECODE, TRANSCRIBE, FASTER
    attrs = Weights.plan_for(LARGE).attributes()
    variants = [Weights.plan_for(Shape(1,64,h,48,13,131)).attributes() for h in [1,4]]
    from .contract import resident_grid
    resident_grid(attrs['sm_count'], attrs['active_per_sm'], attrs['grid'])
    version = {cmd: run(cmd, '--version') for cmd in ['nvcc', 'c++', 'cmake', 'nsys', 'compute-sanitizer']}
    version['cuobjdump'] = run('cuobjdump','--version')
    version['ffmpeg'] = run('ffmpeg', '-version').splitlines()[0]
    files = [Path(whisper.__file__).with_name(f) for f in ('model.py', 'decoding.py', 'transcribe.py', '__init__.py')]
    files += [Path(faster_whisper.__file__).with_name('transcribe.py')]
    sources = {f.parent.name + '/' + f.name: sha(f) for f in files}
    from .contract import read_json
    if sources != read_json(ROOT / 'manifests/source-hashes.json'):
        raise RuntimeError(f'installed Python sources differ from pinned commits: {sources}')
    versions = {d.metadata['Name']: d.version for d in md.distributions() if d.metadata['Name']}
    info = dict(**identity(), python=sys.version, torch=torch.__version__, cuda=torch.version.cuda,
                cudnn=torch.backends.cudnn.version(), tools=version, hardware=attrs, tiny_variants=variants, math=policy,
                driver=run('nvidia-smi','--query-gpu=name,driver_version,memory.total,power.limit','--format=csv'),
                host=platform.platform(), packages=versions, sources=sources, signatures=signatures,
                options={'decode': DECODE, 'transcribe': TRANSCRIBE, 'faster-whisper': FASTER},
                threads={k: os.environ.get(k) for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']})
    if not args.out:
        ap.error('--out required')
    gpu = read_json(ROOT/'manifests/gpu.json')
    info['pinned_release_stack'] = (gpu['linux_release_driver'] in info['driver'] and
                                    gpu['nvcc'] in version['nvcc'] and gpu['nsight_systems'] in version['nsys'])
    write_json(args.out, info)
    if require_device() == 'release' and not info['pinned_release_stack']:
        raise RuntimeError('driver, nvcc or nsys does not match release manifest')
    print(attrs)


if __name__ == '__main__':
    main()
