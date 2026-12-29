"""Gate both CPU frontends against OpenAI, then time only incumbent short vs candidate."""
import argparse
from datetime import UTC, datetime
from hashlib import sha256
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
from statistics import median
from time import perf_counter_ns

import numpy as np
import torch
import whisper

from wmk import short_mel
from wmk.audio import load_pcm
from wmk.contract import ROOT, clips, revision, sha
from experiments.mel_exact import frontend

SEED = 20261227
DEBUG = ('174-84280-0009', '1673-143396-0006')


def original(x):
    # CPU portion of wmk.inference.mel_for_pcm, independent of short dimensions.
    mel = whisper.log_mel_spectrogram(x, n_mels=128, padding=480000)
    return whisper.pad_or_trim(mel[:, :min(mel.shape[-1] - 3000, 3000)], 3000)


def synthetic():
    # Keep bench.short_mel's first 344 synthetic inputs, including its RNG order.
    rng = np.random.default_rng(SEED)
    for n in (1, 159, 160, 319, 640, 16000, 479999, 480000):
        x = np.zeros(n, np.float32)
        yield 'silence', x.copy()
        x[-1] = 1
        yield 'last-impulse', x.copy()
        x[0] = -1
        yield 'both-ends', x
    for i in range(160):
        for n in (i or 160, int(rng.integers(1, 2999)) * 160 + i):
            yield 'noise', rng.standard_normal(n, dtype=np.float32) * .03

    # Every retained width mod 64, including very narrow content. A loud last
    # sample outside the kept frames can still set the shared dynamic range.
    for frames in range(1, 65):
        x = rng.standard_normal(frames * 160 + 159, dtype=np.float32) * 1e-6
        x[-1] = -1
        yield 'late-peak', x
    for gain in (1e-36, 1e-8, 1e-4, 1., 1e14):
        yield 'gain', rng.standard_normal(480000, dtype=np.float32) * gain
    x = np.zeros(497, np.float32)
    x[::2] = -0.0
    yield 'signed-zero', x
    x = rng.standard_normal(32009, dtype=np.float32)
    yield 'strided', x[1::2]
    yield 'reversed', x[::-1]
    x.flags.writeable = False
    yield 'readonly', x


def check(label, x, gate, digest):
    # The resident client canonicalizes storage before calling short. The new
    # frontend is additionally exercised directly on the original view.
    pcm = np.require(x, requirements=['C', 'A', 'W'])
    ref = original(pcm)
    if ref.shape != (128, 3000) or not torch.isfinite(ref).all().item():
        raise AssertionError(f'invalid oracle: {label} {len(x)}')
    ref16 = ref.half()
    for name, y in [('short', short_mel.segment(pcm)), ('candidate', frontend.segment(x))]:
        if y.shape != ref.shape or y.dtype != torch.float32 or y.device.type != 'cpu':
            raise AssertionError(f'invalid output: {label} {len(x)} {name}')
        for dtype, a, b in [(torch.int32, ref, y), (torch.int16, ref16, y.half())]:
            if not torch.equal(a.view(dtype), b.view(dtype)):
                count = (a.view(dtype) != b.view(dtype)).sum().item()
                raise AssertionError(f'{label} n={len(x)} {name}: {count} changed {a.dtype} values')
    for arr in (pcm, ref.numpy(), ref16.numpy()):
        digest.update(arr.tobytes(order='C'))
    gate['counts'][label] = gate['counts'].get(label, 0) + 1
    gate['matched'] += 1


def verify(doc):
    gate = doc['gate'] = dict(matched=0, counts={}, seed=SEED, debug={})
    digest = sha256()
    data = {}
    for row, path in clips('debug'):
        key = row['id']
        if key not in DEBUG or key in data:
            raise ValueError('unexpected debug fixture')
        pcm = load_pcm(path)
        if len(pcm) != row['samples']:
            raise ValueError('unexpected decoded sample count')
        gate['debug'][key] = dict(samples=len(pcm), flac_sha256=row['sha256'],
                                  pcm_sha256=sha256(pcm.tobytes()).hexdigest())
        check(key, pcm, gate, digest)
        data[key] = pcm
    if tuple(data) != DEBUG:
        raise ValueError('expected both original debug clips in manifest order')
    for label, x in synthetic():
        check(label, x, gate, digest)
    if gate['matched'] != 419:
        raise AssertionError('incomplete parity gate')
    gate['pcm_fp32_fp16_sha256'] = digest.hexdigest()
    return data


def pilot(data, blocks, doc):
    paths = {'short': short_mel.segment, 'candidate': frontend.segment}
    report = doc['pilot'] = dict(clock='perf_counter_ns', blocks=blocks,
                                 warmups_per_clip_and_path=8, pairs=[], by_clip={})
    for _ in range(8):
        for pcm in data.values():
            for fn in paths.values():
                fn(pcm)
    # Balance both clip order and arm order in every group of four blocks.
    rng = random.Random(SEED)
    for start in range(0, blocks, 4):
        orders = [(a, b) for a in (1, -1) for b in (1, -1)]
        rng.shuffle(orders)
        for block, (clips_step, arm_step) in enumerate(orders, start=start):
            for key in DEBUG[::clips_step]:
                pcm = data[key]
                arms = tuple(paths)[::arm_step]
                row = dict(block=block, clip=key, first=arms[0])
                for arm in arms:
                    fn = paths[arm]
                    t = perf_counter_ns()
                    fn(pcm)
                    row[arm + '_ns'] = perf_counter_ns() - t
                report['pairs'].append(row)
                arm_step *= -1
    for key in DEBUG:
        rows = [p for p in report['pairs'] if p['clip'] == key]
        report['by_clip'][key] = dict(
            short_median_ms=median(r['short_ns'] for r in rows) / 1e6,
            candidate_median_ms=median(r['candidate_ns'] for r in rows) / 1e6,
            paired_saving_median_ms=median(r['short_ns'] - r['candidate_ns'] for r in rows) / 1e6)


def context():
    sources = ['experiments/mel_exact/frontend.py', 'experiments/mel_exact/probe.py',
               'experiments/mel_exact/test_frontend.py', 'bench/short_mel.py',
               'python/wmk/short_mel.py', 'python/wmk/contract.py', 'python/wmk/transcriber.py',
               'python/wmk/audio.py', 'manifests/audio.json', 'manifests/experiment.json',
               'manifests/gpu.lock']
    hashes = {s: sha(ROOT / s) for s in sources}
    audio = Path(whisper.audio.__file__)
    hashes['whisper/audio.py'] = sha(audio)
    hashes['whisper/assets/mel_filters.npz'] = sha(audio.parent / 'assets/mel_filters.npz')
    versions = {key: importlib.metadata.version(key) for key in
                ('torch', 'numpy', 'openai-whisper', 'av', 'numba', 'llvmlite', 'tiktoken')}
    if versions['av'] != '15.1.0':
        raise ValueError('unexpected PyAV version')
    cpu = next((line.split(':', 1)[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines()
                if line.startswith('model name')), platform.machine())
    return dict(python=platform.python_version(), versions=versions, platform=platform.platform(),
                cpu=cpu, cpu_capability=torch.backends.cpu.get_cpu_capability(),
                torch_build=torch.__config__.show(), threads=torch.get_num_threads(),
                cuda_hidden=os.environ.get('CUDA_VISIBLE_DEVICES') == '',
                thread_env={k: os.getenv(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')},
                affinity=sorted(os.sched_getaffinity(0)), revision=revision(), sha256=hashes)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('out', type=Path, help='new JSON file, also retained on failure')
    p.add_argument('--blocks', type=int, default=32, help='multiple of 4; 0 runs only the gate')
    args = p.parse_args()
    if args.blocks < 0 or args.blocks % 4:
        p.error('--blocks must be a nonnegative multiple of four')
    doc = dict(status='INCOMPLETE', started_utc=datetime.now(UTC).isoformat(),
               scope='CPU mel from resident PCM only. No file read, device transfer, ASR or service timing.')
    with args.out.open('x') as out:
        try:
            if any(os.environ.get(k) != '1' for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS')):
                raise RuntimeError('set OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 before launching')
            torch.set_num_threads(1)
            doc['context'] = context()
            with torch.inference_mode():
                data = verify(doc)
                if args.blocks:
                    pilot(data, args.blocks, doc)
            doc['status'] = 'PASS'
            print('PASS:', doc['gate']['matched'], 'matched FP32 and FP16 arrays per path')
            if args.blocks:
                print(json.dumps(doc['pilot']['by_clip'], indent=2))
        except BaseException as exc:
            doc.update(status='FAIL', error=repr(exc))
            raise
        finally:
            json.dump(doc, out, indent=2, allow_nan=False)
            out.write('\n')


if __name__ == '__main__':
    main()
