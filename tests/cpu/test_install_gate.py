"""Offline checks for the installed short-mel probe. No speech or model access."""
from contextlib import nullcontext
from hashlib import sha256
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tarfile
import venv

import numpy
import pytest

from scripts import dist
from wmk import contract, data
from wmk.contract import ROOT, read_json


@pytest.mark.parametrize('both', [False, True])
def test_debug_preparation(tmp_path, monkeypatch, both):
    rows = [dict(r) for r in read_json(ROOT / 'manifests/audio.json')['clips'] if r['split'] == 'debug']
    assert len(rows) == 2
    payloads = {r['id']: r['id'].encode() for r in rows}
    for r in rows:
        r['sha256'] = sha256(payloads[r['id']]).hexdigest()
    calls = []

    def archive(source, archives):
        assert source == 'dev-clean' and archives is None
        return nullcontext(None)

    def speech(stream, source, selection):
        calls.append(selection)
        for uid, split in selection:
            assert split == 'debug' and source == 'dev-clean'
            yield next(r for r in rows if r['id'] == uid), payloads[uid]

    monkeypatch.setenv('WMK_DATA', str(tmp_path))
    monkeypatch.setattr(data, '_verified_archive', archive)
    monkeypatch.setattr(data, '_speech', speech)
    script = ROOT / 'scripts/dist-debug.py'
    monkeypatch.setattr(contract, 'DATA', tmp_path)
    monkeypatch.setattr(contract, 'read_json', lambda _: {'clips': rows})
    main = runpy.run_path(str(script))['main']
    monkeypatch.setattr(sys, 'argv', [str(script)] + (['--both-debug'] if both else []))
    main()
    expected = rows if both else rows[:1]
    assert calls == [[(r['id'], 'debug') for r in expected]]
    assert (tmp_path / rows[1]['file']).exists() == both
    if not both:
        sys.argv.append('--both-debug')
        main()
        assert calls[-1] == [(rows[1]['id'], 'debug')]
    main()
    assert len(calls) == (1 if both else 2)
    (tmp_path / rows[1]['file']).write_bytes(b'bad')
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        main()
    rows[1]['source'] = 'test-clean'
    with pytest.raises(ValueError, match='unexpected debug fixture'):
        main()


def test_installed_gate_from_caller(tmp_path):
    if not (ROOT / 'LICENSE').exists() and (ROOT / '.revision').is_file():
        pytest.skip('source-only GPU staging bundle omits redistribution files')
    files = {p: ((ROOT / p).stat().st_mode & 0o777, (ROOT / p).read_bytes()) for p in dist.REQUIRED}
    archive = tmp_path / 'client.tar.gz'
    dist.package(archive, 'layout-only', files)
    with tarfile.open(archive) as tar:
        tar.extractall(tmp_path, filter='data')
    app = tmp_path / dist.NAME
    guide = app / 'docs/install.md'
    for target in re.findall(r'\]\(([^)#]+)', guide.read_text()):
        if '://' not in target:
            assert (guide.parent / target).exists()
    venv.EnvBuilder(symlinks=True).create(app / '.venv')
    site = next((app / '.venv/lib').glob('python*/site-packages'))
    source = Path(numpy.__file__).resolve().parent
    (site / 'numpy').symlink_to(source)
    if (libs := source.with_name('numpy.libs')).is_dir():
        (site / 'numpy.libs').symlink_to(libs)
    caller = tmp_path / 'caller'
    caller.mkdir()
    (caller / 'bench.py').write_text('raise RuntimeError("wrong bench")')
    env = dict(PATH=os.environ['PATH'], PYTHONPATH=str(caller), WMK_DATA=str(caller / 'cache'))
    for args, marker in [(['-m', 'bench.short_mel', '--help'], 'Probe the shorter silent extension'),
                         ([app / 'scripts/dist-debug.py', '--help'], '--both-debug')]:
        output = subprocess.check_output([app / 'scripts/dist-python.sh', *args], cwd=caller, env=env, text=True)
        assert marker in output
    assert not (caller / 'cache').exists()
