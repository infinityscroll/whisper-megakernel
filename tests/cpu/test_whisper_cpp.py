"""Synthetic protocol tests only. No model, CUDA installation, upstream checkout or network."""
import base64
from collections import Counter
import json
import shutil
import struct
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from wmk.contract import ROOT, read_json, write_json

if (ROOT / '.revision').exists() and not (ROOT / 'integrations/whisper_cpp').exists():
    pytest.skip('optional control omitted from source-only staging bundle', allow_module_level=True)

from integrations.whisper_cpp import prepare, run


def test_cpp_selects_last_row_resets_positions_and_never_steps_past_stop(tmp_path):
    cxx = shutil.which('c++')
    if not cxx:
        pytest.skip('requires a host C++17 compiler')
    # Exercise the production native loop, feeding intentionally misleading
    # prompt rows, ties, suppressed winners, a late EOT and a full-length chain.
    code = r'''
#include "greedy.hpp"
#include <algorithm>
#include <cassert>
int main() {
    const std::vector<int> blocked{ALWAYS};
    Greedy g(blocked, {FIRST});
    std::vector<float> rows(4 * 51866);
    auto run = [&](int end) {
        int calls = 0;
        auto ids = g.run([&](const int32_t *tokens, int n, int past) {
            int d = calls++;
            assert(d < 224 && d <= end);
            if (d == 0) {
                const int prompt[] = {PROMPT};
                assert(past == 0 && n == 4 && std::equal(tokens, tokens + n, prompt));
            } else {
                assert(n == 1 && past == d + 3 && tokens[0] == (d == 1 ? 100 : 220));
            }
            float* row = rows.data() + (n - 1) * 51866;
            std::fill_n(row, 51866, -100.f);
            for (int id : blocked) row[id] = 10;
            row[100] = row[101] = 1;
            row[220] = 2;
            row[50257] = (d == end || d == 0) ? 3 : 0;
            return rows.data();
        });
        assert(int(ids.size()) == calls && calls == std::min(end + 1, 224));
        assert(ids.back() == (end < 224 ? 50257 : 220));
    };
    run(1); run(223); run(224); run(2);
    rows[3 * 51866 + blocked.front()] = std::numeric_limits<float>::quiet_NaN();
    try { g.run([&](auto...){ return rows.data(); }); return 1; }
    catch (const std::runtime_error&) {}
}
'''
    for key, field in [('ALWAYS', 'always'), ('FIRST', 'first_only'), ('PROMPT', 'prompt')]:
        code = code.replace(key, ','.join(map(str, run.TOKENS[field])))
    binary = tmp_path / 'greedy'
    subprocess.run([cxx, '-std=c++17', '-O2', '-I', prepare.HERE, '-x', 'c++', '-', '-o', binary],
                   input=code, text=True, check=True)
    subprocess.run([binary], check=True, timeout=10)


def test_conversion_checks_values_types_and_token_order(tmp_path):
    mel = np.zeros((128, 201), dtype='<f4')
    np.savez(tmp_path / 'mel_filters.npz', mel_128=mel)
    payload = bytearray(struct.pack('<14i', 0x67676d6c, 51866, 1500, 1280, 20, 32, 448, 1280, 20, 32,
                                    128, 1, 128, 201) + mel.tobytes() + struct.pack('<i', 50257))
    with (tmp_path / 'multilingual.tiktoken').open('wb') as f:
        for i in range(50257):
            token = struct.pack('<H', i)
            f.write(base64.b64encode(token) + f' {i}\n'.encode())
            payload += struct.pack('<i', 2) + token
    matrix = np.arange(6, dtype='<f2').reshape(2, 3)
    tensors = {}
    for name, shape, dtype in [('weight', (3, 2), 1), ('encoder.conv1.bias', (1, 6), 0),
                               ('decoder.positional_embedding', (3, 2), 0)]:
        tensors[name] = SimpleNamespace(numpy=lambda bias='bias' in name: matrix.flatten() if bias else matrix)
        payload += struct.pack('<5i', 2, len(name), dtype, *shape) + name.encode()
        payload += matrix.astype('<f2' if dtype else '<f4').tobytes()
    path = tmp_path / 'tiny-stream'
    path.write_bytes(payload)
    assert prepare.verify_conversion(path, tmp_path, tensors) == {'F32': 2, 'F16': 1}
    for offset in (44, 56 + mel.nbytes + 8, -1):
        corrupt = bytearray(payload)
        corrupt[offset] ^= 1
        path.write_bytes(corrupt)
        with pytest.raises(ValueError, match='conversion mismatch'):
            prepare.verify_conversion(path, tmp_path, tensors)


def native(ids):
    eot = ids[-1] == 50257
    return dict(prompt=run.TOKENS['prompt'], text=' We', cap=224, steps=len(ids) - 1, decisions=len(ids),
                selected_ids=ids, output_ids=ids[:-1] if eot else ids, stop_reason='eot' if eot else 'length',
                truncated=not eot)


def test_decisions_expose_special_tokens_masks_and_both_caps():
    for ids in ([492, 220, 50257], [492] * 224, [492] * 223 + [50257]):
        run.check_native(native(ids))
    for ids in ([220, 50257], [492, 1, 50257], [50257], [492] * 220, [492, 50257, 492], [50365, 50257]):
        with pytest.raises(ValueError):
            run.check_native(native(ids))


def test_pair_order_and_review_require_identical_complete_debug_inputs(tmp_path):
    rows, order = [], Counter()
    clips = run.cases('debug')
    assert list(run.schedule(False)) == list(run.schedule(False))
    for i, req in enumerate(run.schedule(False)):
        cid = req['clip_id']
        if req['stage'] == 'timed':
            order[req['scope'], req['mode'], req['predecessor']] += 1
        out = native([492, 50257])
        if req['mode'] == run.WMK:
            out.update(backend='openai', mode='full', text='We')
        t = i * 2_000_000
        sample = dict(sm_mhz=2000, mem_mhz=12000, temp_c=50, power_w=150, used_mib=1024, compute_processes=2)
        rows.append(dict(**req, output=out, start_ns=t, end_ns=t+1_000_000, ids_end_ns=t+900_000, latency_ms=1.,
                         before=sample, after=sample, clip_sha256=clips[cid]['sha256'], pcm_sha256=run.PCM[cid],
                         reference=clips[cid]['text'], normalized_text='we', normalized_reference='we'))
    assert len(rows) == 48 and len(order) == 8 and set(order.values()) == {5}
    assert [r['mode'] for r in run.schedule(True)] == [run.NATIVE] * 2
    path = tmp_path / 'rows'

    def check(items):
        path.write_text(''.join(json.dumps(r) + '\n' for r in items))
        return run.review(path, False)

    summary = check(rows)
    assert set(summary) == {'file', 'pcm'}
    for row in summary.values():
        assert row['primary'] is False and row['conservative_primary_gate'] is None
        assert row['disagreements']['text'] == 2 and row['disagreements']['selected_ids'] == 0
        assert row['disagreements']['stripped_text'] == 0
        assert row['metrics'][run.NATIVE]['timed_requests'] == 10
        assert row['metrics'][run.NATIVE]['median_to_final_id_ms'] == .9
        assert row['metrics'][run.NATIVE]['observed_truncated_clips'] == 0
    for bad in (rows[:-1], rows + [rows[0]], [dict(rows[0], pcm_sha256='changed'), *rows[1:]],
                [*rows[:-1], dict(rows[-1], start_ns=0)]):
        with pytest.raises(ValueError):
            check(bad)


def test_changed_build_fails_before_opening_inputs_and_preserves_failure(tmp_path):
    receipt = prepare.pins()
    receipt['checkpoint_sha256'] = 'wrong-source'
    write_json(tmp_path / 'build.json', receipt)
    out = tmp_path / 'trial'
    kwargs = dict(smoke=False, threads=4, flash_attn=True, cublas='auto')
    with pytest.raises(ValueError, match='conversion/build'):
        run.run(tmp_path, out, **kwargs)
    evidence = read_json(out / 'evidence.json')
    assert evidence['status'] == 'FAIL' and not evidence['math_qualified'] and not evidence['workers']
    with pytest.raises(FileExistsError):
        run.run(tmp_path, out, **kwargs)
