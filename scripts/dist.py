#!/usr/bin/env python3
"""Write a deterministic, source-only client tarball from one committed tree."""
import argparse
import gzip
import hashlib
import io
from pathlib import Path
import subprocess
import tarfile

ROOT = Path(__file__).resolve().parents[1]
NAME = 'whisper-megakernel'
REQUIRED = set('''
LICENSE THIRD_PARTY.md docs/install.md CMakeLists.txt
examples/live_endpoint.py results/optimized/demo.json
scripts/setup.sh scripts/env.sh scripts/build.sh scripts/native.sh scripts/dist-python.sh scripts/doctor.sh
scripts/dist-debug.py bench/__init__.py bench/short_mel.py
csrc/bindings.cpp csrc/decoder.cu csrc/decoder.h csrc/isa_probe.cu csrc/prefill_audit.cpp
manifests/audio.json manifests/experiment.json manifests/models.json manifests/tokens.json
manifests/source-hashes.json manifests/gpu.json manifests/gpu.lock
python/wmk/__init__.py python/wmk/audio.py python/wmk/contract.py python/wmk/ct2.py python/wmk/data.py
python/wmk/doctor.py python/wmk/endpoint.py python/wmk/environment.py python/wmk/inference.py
python/wmk/models.py python/wmk/options.py python/wmk/runtime.py python/wmk/transcriber.py
python/wmk/graph_front.py python/wmk/schedules.py python/wmk/short_mel.py python/whisper_megakernel.py
'''.split())


def tracked():
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT)

    rev = git('rev-parse', '--verify', 'HEAD').decode().strip()
    files = {}
    for entry in git('ls-tree', '-rz', rev, '--', *sorted(REQUIRED)).split(b'\0')[:-1]:
        meta, path = entry.decode().split('\t', 1)
        mode, kind, oid = meta.split()
        if path not in REQUIRED or kind != 'blob' or mode not in ('100644', '100755'):
            raise SystemExit(f'not an allowed regular source file: {path}')
        files[path] = (int(mode[-3:], 8), git('cat-file', 'blob', oid))
    return rev, files


def package(destination, rev, files):
    if files.keys() != REQUIRED:
        raise SystemExit(f'commit the exact client sources first; mismatches: {sorted(REQUIRED ^ files.keys())}')
    files = {**files, '.revision': (0o644, (rev + '\n').encode())}
    with destination.open('xb') as stream, gzip.GzipFile('', 'wb', fileobj=stream, mtime=0) as gz, \
            tarfile.open(fileobj=gz, mode='w') as archive:
        for path, (mode, data) in sorted(files.items()):
            member = tarfile.TarInfo(f'{NAME}/{path}')
            member.mode, member.size = mode, len(data)
            archive.addfile(member, io.BytesIO(data))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path, help='new .tar.gz file (never overwritten)')
    out = parser.parse_args().destination
    package(out, *tracked())
    print(hashlib.sha256(out.read_bytes()).hexdigest(), ' ' + out.name)
