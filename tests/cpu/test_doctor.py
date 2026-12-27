"""Offline source-layout and rejection checks. No device, weights or network."""
import json
import os
from pathlib import Path
import subprocess
import sysconfig
import tarfile
import venv

import numpy
import pytest

from scripts import dist
from wmk import doctor
from wmk.contract import ROOT, read_json, sha


def test_loaded_preset_and_residency():
    # Historical metadata exercises the validator only, not a new GPU result.
    archive = ROOT / 'results/optimized/environment.json'
    if not archive.exists() and (ROOT / '.revision').is_file():
        pytest.skip('source-only GPU staging bundle omits historical inventory')
    ordered = read_json(archive)['hardware']
    doctor.check_plan(ordered, role='development', preset='ordered')
    with pytest.raises(ValueError):
        doctor.check_plan(ordered, preset='ordered')  # not a desktop run
    with pytest.raises(ValueError):
        doctor.check_plan(ordered, role='development')  # not portable
    # Explicitly synthetic geometry. Test the CLI's exact starting schedule.
    portable = dict(ordered, name=doctor.DEVICES['release'], load_bits=32, grid_factor=1,
                    grid=2, sm_count=2, active_per_sm=2, norm_early=False, paired_down=False,
                    fused_probabilities=False, values8=False, key_tile=False, local_norm=False, striped=False)
    doctor.check_plan(portable)
    for change in (dict(clock_probe=True), dict(binary_version=100), dict(cooperative=False),
                   dict(grid=4), dict(grid_factor=2), dict(active_per_sm=0), dict(active_per_sm=None),
                   dict(threads=128), dict(striped=True), dict(key_tile=True), dict(load_bits=128),
                   dict(name=doctor.DEVICES['release'] + ' Laptop GPU')):
        with pytest.raises(ValueError):
            doctor.check_plan({**portable, **change})


def test_no_silent_preset_or_per_knob_changes():
    env = dict(WMK_PRESET='portable')
    doctor.check_settings(env)
    doctor.check_settings(dict(WMK_ROLE='development', WMK_PRESET='ordered'), role='development', preset='ordered')
    for change in (dict(WMK_PRESET='ordered'), dict(WMK_TRIAL='x'), dict(WMK_ROLE='development'),
                   dict(WMK_GRID_FACTOR='1'), dict(WMK_CLOCKS='ON'), dict(WMK_VECTOR_X='ON')):
        with pytest.raises(ValueError):
            doctor.check_settings({**env, **change})
    with pytest.raises(ValueError):
        doctor.check_settings({})


def test_single_physical_device_and_exact_role():
    desktop, pro = doctor.DEVICES['release'], doctor.DEVICES['development']
    line = f'{desktop}, 595.71.05'
    doctor.check_host('release', desktop, line)
    doctor.check_host('development', pro, f'{pro}, 620.70.10')
    for name, driver in [(pro, line), (desktop + ' Laptop GPU', line), (desktop, line+'\n'+line),
                         (desktop, f'{desktop}, 620.70.10'), (desktop, 'unavailable')]:
        with pytest.raises(ValueError):
            doctor.check_host('release', name, driver)


def test_ct2_library_order_is_explicit(tmp_path):
    (tmp_path / '.build').mkdir()
    (tmp_path / '.build/libs').write_text(str(tmp_path) + '\n')
    with pytest.raises(ValueError, match='reordered'):
        doctor.ct2_library(tmp_path, {'LD_LIBRARY_PATH': f'/other:{tmp_path}'})
    env = {'LD_LIBRARY_PATH': f'{tmp_path}:/other'}
    with pytest.raises(ValueError, match='cuBLAS 12'):
        doctor.ct2_library(tmp_path, env)
    script_target = tmp_path / 'libcublas.so.12'
    script_target.touch()  # search order only, not an executable or ABI test
    assert doctor.ct2_library(tmp_path, env) == str(script_target)


def test_active_extension_path_digest_and_alias(tmp_path):
    build = tmp_path / '.build/release.test'
    build.mkdir(parents=True)
    link = build.parent / 'current'
    link.symlink_to(build)
    path = build / ('_wmk' + sysconfig.get_config_var('EXT_SUFFIX'))
    path.write_bytes(b'not executable; only the path and digest are tested')
    (build / 'sha256').write_text(f'{sha(path)}  {path}\n')
    assert doctor.checked_extension(tmp_path, link / path.name) == (str(path), sha(path))
    alias = build.parent / 'trial-other'
    alias.symlink_to(build)
    with pytest.raises(ValueError):
        doctor.checked_extension(tmp_path, alias / path.name)
    path.write_bytes(b'changed')
    with pytest.raises(ValueError, match='receipt'):
        doctor.checked_extension(tmp_path, path)
    link.unlink()
    link.symlink_to(alias)
    with pytest.raises(ValueError, match='alias'):
        doctor.checked_extension(tmp_path, path)


def test_relocated_client_from_numpy_only_venv(tmp_path):
    if not (ROOT / 'LICENSE').exists() and (ROOT / '.revision').is_file():
        pytest.skip('source-only GPU staging bundle omits redistribution files')
    # Use the same exact allowlist and writer even when testing before commit.
    files = {p: ((ROOT / p).stat().st_mode & 0o777, (ROOT / p).read_bytes()) for p in dist.REQUIRED}
    archive = tmp_path / 'source.tar.gz'
    with pytest.raises(SystemExit):
        dist.package(archive, 'layout-only', {**files, '.env': (0o644, b'')})
    dist.package(archive, 'layout-only', files)
    repeat = tmp_path / 'repeat.tar.gz'
    dist.package(repeat, 'layout-only', files)
    assert sha(archive) == sha(repeat)
    with pytest.raises(FileExistsError):
        dist.package(archive, 'layout-only', files)
    with tarfile.open(archive) as tar:
        assert all(m.isfile() for m in tar)
        assert set(tar.getnames()) == {f'{dist.NAME}/{p}' for p in files.keys() | {'.revision'}}
        tar.extractall(tmp_path, filter='data')
    app = tmp_path / dist.NAME
    venv.EnvBuilder(symlinks=True).create(app / '.venv')
    # Reuse only the installed CPU dependency; no pip, wheel cache or network.
    site = next((app / '.venv/lib').glob('python*/site-packages'))
    source = Path(numpy.__file__).resolve().parent
    (site / 'numpy').symlink_to(source)
    if (libs := source.with_name('numpy.libs')).is_dir():
        (site / 'numpy.libs').symlink_to(libs)
    (tmp_path / 'wmk.py').write_text('raise RuntimeError("caller shadowed package")')
    env = dict(PATH=os.environ['PATH'], PYTHONPATH=str(tmp_path), WMK_DATA=str(tmp_path / 'empty'))
    cmd = [app / 'scripts/doctor.sh', '--import-only']
    info = json.loads(subprocess.check_output(cmd, env=env, cwd=tmp_path, text=True))
    assert info['check'] == 'import-only' and info['revision'] == 'layout-only'
    assert info['root'] == str(app) and not Path(info['data']).exists()
    assert info['client'] == str(app / 'python/wmk/transcriber.py')
    assert info['endpoint'] == str(app / 'python/wmk/endpoint.py')
    (app / '.build').mkdir()
    (app / '.build/libs').write_text(str(tmp_path / 'ct2-libs') + '\n')
    probe = 'import os; print(os.getcwd(), os.environ["LD_LIBRARY_PATH"].split(":")[0])'
    output = subprocess.check_output([app / 'scripts/dist-python.sh', '-c', probe], env=env, cwd=tmp_path, text=True)
    assert output.strip() == f'{tmp_path} {tmp_path / "ct2-libs"}'
    for cache in ('', 'relative'):
        bad = subprocess.run(cmd, env={**env, 'WMK_DATA': cache}, cwd=tmp_path, capture_output=True)
        assert bad.returncode and b'WMK_DATA' in bad.stderr
