"""Fetch pinned public sources, convert a local large-v3.pt and build the Linux benchmark."""
import argparse
import base64
from collections import Counter
from pathlib import Path
import platform
import struct
import subprocess
import sys
import tarfile
from time import perf_counter

import numpy as np

from bench.client_plan import check_manifest, require
from wmk import models
from wmk.contract import MODELS, ROOT, read_json, sha, write_json

HERE = Path(__file__).resolve().parent
PINS = read_json(ROOT / 'manifests/competitors.json')
CPP = PINS['sources']['whisper-cpp']
ARCHIVE = '4d46e659151f31535b3947e322a58b0c604d3cbe93dfb284294e989a19d25ad7'
ASSETS = {'mel_filters.npz': '7450ae70723a5ef9d341e3cee628c7cb0177f36ce42c44b7ed2bf3325f0f6d4c',
          'multilingual.tiktoken': 'b34b360dbb493e781e479794586d661700670d65564001f23024971d1f2fa126'}
MODEL = 'ggml-large-v3-f16.bin'
WORKER = 'build/wmk-whisper-cpp'


def pins():
    check_manifest()
    require(PINS['sources']['openai']['revision'] == MODELS['openai']['revision'], 'OpenAI revision drift')
    return dict(whisper_cpp=CPP['revision'], source_tar_sha256=ARCHIVE, assets_sha256=ASSETS,
                checkpoint='large-v3.pt', checkpoint_sha256=MODELS['openai']['sha256'],
                openai=MODELS['openai']['revision'], ggml=MODEL, storage='F16 with selected F32 tensors',
                driver_sha256={name: sha(HERE / name) for name in ('CMakeLists.txt', 'driver.cpp', 'greedy.hpp', 'prepare.py')})


def sources(work):
    rev = CPP['revision']
    archive = work / 'whisper.cpp.tar.gz'
    models.fetch((f'https://codeload.github.com/ggml-org/whisper.cpp/tar.gz/{rev}', archive, ARCHIVE))
    with tarfile.open(archive) as tar:
        tar.extractall(work, filter='data')
    cpp = work / ('whisper.cpp-' + rev)
    for path, digest in CPP['source_sha256'].items():
        models.verified(cpp / path, digest)
    base = 'https://raw.githubusercontent.com/openai/whisper/' + MODELS['openai']['revision']
    for name, digest in ASSETS.items():
        path = 'whisper/assets/' + name
        models.fetch((f'{base}/{path}', work / 'openai' / path, digest))
    return cpp


def verify_conversion(path, assets, tensors):
    """Check the entire legacy GGML stream, not filenames or F16 header alone."""
    def expect(data, label):
        require(f.read(len(data)) == data, f'conversion mismatch: {label}')

    counts = Counter()
    with path.open('rb') as f:
        expect(struct.pack('<14i', 0x67676d6c, 51866, 1500, 1280, 20, 32, 448, 1280, 20, 32, 128, 1,
                           128, 201), 'large-v3/F16 header')
        with np.load(assets / 'mel_filters.npz') as filters:
            expect(filters['mel_128'].astype('<f4').tobytes(), 'mel filters')
        lines = (assets / 'multilingual.tiktoken').read_bytes().splitlines()
        require(len(lines) == 50257, 'not the multilingual tokenizer')
        expect(struct.pack('<i', len(lines)), 'token count')
        for i, line in enumerate(lines):
            token, rank = line.split()
            require(int(rank) == i, 'tokenizer rank')
            token = base64.b64decode(token)
            expect(struct.pack('<i', len(token)) + token, f'token {i}')
        for key, tensor in tensors.items():
            a = tensor.numpy().squeeze()
            bias = key in ('encoder.conv1.bias', 'encoder.conv2.bias')
            f32 = a.ndim == 1 or bias or key.endswith('.positional_embedding')
            if bias:
                a = a.reshape(-1, 1)
            name = key.encode()
            expect(struct.pack('<iii', a.ndim, len(name), int(not f32)), key)
            expect(struct.pack('<' + 'i' * a.ndim, *reversed(a.shape)) + name, key)
            expect(a.astype('<f4' if f32 else '<f2', copy=False).tobytes(), key)
            counts['F32' if f32 else 'F16'] += 1
        require(counts['F16'] and counts['F32'] and not f.read(1), 'missing or trailing tensor data')
    return dict(counts)


def prepare(work, jobs, graphs):
    require((platform.system(), platform.machine()) == ('Linux', 'x86_64') and 1 <= jobs <= 8,
            'Linux x86_64 only; use 1-8 jobs')
    receipt = pins()
    work.mkdir(parents=True)
    start = perf_counter()
    pt = models.verified(models.OPENAI, receipt['checkpoint_sha256'])
    receipt['verify_checkpoint_s'] = perf_counter() - start
    cpp = sources(work)
    start = perf_counter()
    # No fourth argument: even a literal "false" would select F32.
    with (work / 'conversion.log').open('x') as log:
        subprocess.run([sys.executable, cpp / 'models/convert-pt-to-ggml.py', pt, work / 'openai', work],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    receipt['conversion_s'] = perf_counter() - start
    import torch
    ckpt = torch.load(pt, map_location='cpu', weights_only=True)
    ggml = work / 'ggml-model.bin'
    receipt['checked_tensors'] = verify_conversion(ggml, work / 'openai/whisper/assets', ckpt['model_state_dict'])
    del ckpt
    ggml.rename(work / MODEL)
    digest = sha(work / MODEL)
    reference = PINS['checkpoints']['ggml_reference']['sha256']['ggml-large-v3.bin']
    receipt.update(ggml_sha256=digest, published_ggml_bytes_match=(digest == reference),
                   torch=torch.__version__, numpy=np.__version__)
    print('Verified local conversion:', digest, 'published digest match:', digest == reference, flush=True)
    build = work / 'build'
    options = ['-DCMAKE_BUILD_TYPE=Release', '-DCMAKE_CUDA_ARCHITECTURES=120', '-DCMAKE_CUDA_RUNTIME_LIBRARY=Shared',
               '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON', '-DGGML_CUDA_GRAPHS=' + ('ON' if graphs else 'OFF')]
    start = perf_counter()
    subprocess.run(['cmake', '-S', HERE, '-B', build, '-G', 'Ninja', f'-DWHISPER_CPP={cpp}', *options], check=True)
    subprocess.run(['cmake', '--build', build, '--parallel', str(jobs), '--target', 'wmk-whisper-cpp'], check=True)
    receipt.update(build_s=perf_counter() - start, options=options, graphs_requested=graphs,
                   compile_commands_sha256=sha(build / 'compile_commands.json'), binary_sha256=sha(work / WORKER),
                   tools={t: subprocess.check_output([t, '--version'], text=True) for t in ('cmake', 'nvcc', 'c++', 'ninja')},
                   libraries=subprocess.check_output(['ldd', work / WORKER], text=True))
    write_json(work / 'build.json', receipt)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path, help='new scratch directory outside the checkout')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--graphs', action='store_true', help='separate build; this does not prove replay')
    a = p.parse_args()
    prepare(a.work.resolve(), a.jobs, a.graphs)
