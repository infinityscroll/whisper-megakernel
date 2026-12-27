"""Only download pinned public inputs directly to the Linux GPU host."""
import concurrent.futures
import os
import shutil
import tempfile
import time
import urllib.request
from pathlib import Path

from .contract import DATA, MODELS, sha

OPENAI = DATA / 'models' / 'large-v3.pt'
FASTER_DIR = DATA / 'models' / 'systran'


def inputs():
    d = MODELS['openai']
    yield d['url'], OPENAI, d['sha256']
    s = MODELS['systran']
    for name, digest in s['sha256'].items():
        yield f"{s['repo']}/resolve/{s['revision']}/{name}", FASTER_DIR / name, digest


def verified(path, expected):
    if sha(path) != expected:
        raise ValueError(f'checksum mismatch, not loading or overwriting {path}')
    return str(path)


def fetch(row):
    url, path, digest = row
    if path.exists():
        return verified(path, digest)
    path.parent.mkdir(exist_ok=True, parents=True)
    for attempt in range(3):
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as out:
                tmp = Path(out.name)
                with urllib.request.urlopen(url, timeout=90) as response:
                    shutil.copyfileobj(response, out, 4 << 20)
            verified(tmp, digest)
            os.link(tmp, path)
            return str(path)
        except (OSError, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if 'tmp' in locals():
                tmp.unlink(missing_ok=True)


def load_openai():
    import whisper
    from .environment import configure
    configure()
    path = verified(OPENAI, MODELS['openai']['sha256'])
    model = whisper.load_model(path, device='cpu').eval().to('cuda')
    d = model.dims
    if (d.n_text_state, d.n_text_layer, d.n_text_head, d.n_text_ctx, d.n_audio_ctx, d.n_vocab,
            d.n_mels, model.num_languages) != (1280,32,20,448,1500,51866,128,100):
        raise ValueError('not multilingual large-v3')
    return model


def load_faster():
    from faster_whisper import WhisperModel
    for _, path, digest in list(inputs())[1:]:
        verified(path, digest)
    out = WhisperModel(str(FASTER_DIR), device='cuda', device_index=0, compute_type='float16',
                       num_workers=1, local_files_only=True)
    if out.max_length != 448 or out.model.compute_type != 'float16':
        raise RuntimeError('wrong CTranslate2 compute type or length')
    return out


if __name__ == '__main__':
    from .environment import require_device
    require_device()
    with concurrent.futures.ThreadPoolExecutor(3) as pool:
        for name in pool.map(fetch, inputs()):
            print('verified', name, flush=True)
