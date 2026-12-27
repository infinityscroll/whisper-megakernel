"""Synthetic fixtures for the report gates. No device, model, or corpus required."""

import json

import numpy as np
import pytest

from bench import report as r


IDENTITY = {"device": "NVIDIA GeForce RTX 5090", "compute_capability": [12, 0], "visible_gpus": 1,
            "revision": "a" * 40, "binary_sha256": "b" * 64}


def write(path, data):
    if path.suffix == ".jsonl":
        path.write_text("".join(json.dumps(row) + "\n" for row in data))
    else:
        path.write_text(json.dumps(data))


def fixture(path, n=32, device="NVIDIA GeForce RTX 5090"):
    identity = dict(IDENTITY, device=device)
    clips = [dict(id=str(i), split="test" if i < n else "debug", speaker=str(100 + i),
                  file=f"{i}.wav", duration_s=2, sha256=f"{i:064x}", text="One two") for i in range(n + 2)]
    write(path / "audio.json", {"clips": clips})
    write(path / "evidence.json", dict(identity, matched=True, comparable=True, bandwidth_gbs=1000,
                                       validation={m: "PASS" for m in r.MODES}))
    rows = []
    for mode, ms in zip(r.MODES, (80, 160, 200, 210, 220, 100), strict=True):
        for clip in clips[:n]:
            for rep in range(5):
                rows.append(dict(identity, mode=mode, clip_id=clip["id"], rep=rep, latency_ms=ms + rep - 2,
                                 duration_s=2, text="One two", normalized_text="one two", normalized_reference="one two",
                                 selected_ids=[12, 13, 50257] if mode in r.WRAPPER else None, stop_reason="eot",
                                 tokens=2, peak_mib=123, cached_ms=100 if mode == "reference" else None))
    write(path / "timings.jsonl", rows)
    replay = []
    for mode, k, us in zip(r.WRAPPER, (1, 32, 20), (1000, 2000, 3000), strict=True):
        write(path / f"trace-{mode}.json", dict(identity, status="PASS", mode=mode, steps=2,
                                                 scope="transcription", kernels=2 * k, launches_per_step=[k, k]))
        for clip in clips[n:]:
            for p in r.POSITIONS:
                for rep in range(5):
                    replay.append(dict(identity, mode=mode, clip_id=clip["id"], rep=rep,
                                       position=p, us=us + p + rep - 2, forced=p >= 128))
    write(path / "replay.jsonl", replay)
    return rows, replay


def render(path):
    return r.report(path, path / "audio.json")


def test_empty_cli(tmp_path, capsys):
    out = tmp_path / "docs" / "report.md"
    r.main(["--results", str(tmp_path), "--manifest", str(tmp_path / "audio.json"), "--out", str(out)])
    assert "not run" in capsys.readouterr().out
    assert "UNVERIFIED" in out.read_text() and "NOT RUN" in out.read_text()


def test_threshold_and_report(tmp_path):
    fixture(tmp_path)
    text = render(tmp_path)
    assert "Stretch: **HIT**" in text and "comparison: **COMPLETE**" in text
    assert "1 (2/2)" in text and "32 (64/2)" in text and "p=447 (2/2 synthetic)" in text
    assert "| full | 1 (2/2) | 1004.00" in text and "| 80.000 | 80.000 | 0.00% (0/64)" in text
    assert "| full | 32/32; 160/160 | 0.0400 | 25.00 (160) | 123.0 (160)" in text
    assert "| File-to-text | 32 | 160 | +50.00% [+50.00%, +50.00%] | 2.000×" in text
    assert "Full vs faster-whisper: reduction +20.00%" in text and "speedup 1.250×" in text
    assert "gain persisted" in text


def test_corpus_wer_not_mean_of_clip_wer():
    rows = [{"normalized_reference": "a b c", "normalized_text": "a b c"},
            {"normalized_reference": "d", "normalized_text": ""}]
    assert r.corpus(rows) == (1, 4)


@pytest.mark.parametrize("change", ["quality", "speed"])
def test_missed_is_not_unverified(tmp_path, change):
    rows, _ = fixture(tmp_path)
    for row in rows:
        if row["mode"] == "full" and change == "speed":
            row["latency_ms"] += 1
        elif row["mode"] in ("full", "layerwise") and row["clip_id"] == "0" and change == "quality":
            row.update(text="One", normalized_text="one")
    write(tmp_path / "timings.jsonl", rows)
    text = render(tmp_path)
    assert "**MISSED**" in text
    if change == "quality":
        assert "1.56% (1/64)" in text
        assert "+1.56 percentage points (95% CI" in text and "No observed WER increase: no" in text
    else:
        assert "Latency threshold: missed" in text


def test_pair_by_clip_and_pass_not_row_or_ratio():
    left = {"x": {1: 1000, 0: 1}, "y": {2: 10}, "z": {0: 8}, "w": {3: 5}}
    right = {"y": {2: 100}, "z": {0: 10}, "w": {0: 1}, "x": {0: 1}}
    assert r.pairs(left, right) == [[(1, 1)], [(10, 100)], [(8, 10)]]
    # Ratio of medians = 8/10, median of ratios = .8 here; distinct values below.
    value, _ = r.paired_reduction([1, 2, 3], [100, 1, 2])
    assert value == 0  # 1 - 2/2, not 1 - median(.01, 2, 1.5)
    _, ci = r.paired_reduction([2, 300, 800], [4, 600, 1600])
    np.testing.assert_allclose(ci, [0.5, 0.5])  # only paired resampling preserves the ratio
    assert r.paired_reduction([2], [1]) == (-1, None)


def test_diagnostic_subset_and_failures_visible(tmp_path):
    rows, _ = fixture(tmp_path, n=3)
    for row in rows:
        if row["mode"] == "full":
            row["latency_ms"] += 10 * int(row["clip_id"])
    rows[0].update(text="A | <x>\nB", normalized_text="a b")
    rows[-1] = {"mode": "faster-whisper", "clip_id": "2", "rep": 4, "status": "FAIL", "error": "OOM"}
    write(tmp_path / "timings.jsonl", rows)
    text = render(tmp_path)
    assert "**UNVERIFIED**" in text and "**BLOCKED**" in text
    assert "FAIL: OOM" in text and "3/3; 14/15" in text and "3 clips; 14 pass pairs" in text
    assert "| 90.000 | 99.000 |" in text and "0.00% (0/6)" in text
    assert "full repeat disagreement" in text and "&#124; &lt;x&gt;\\nB" in text


@pytest.mark.parametrize("device", ["NVIDIA GeForce RTX 5090 Laptop GPU", "NVIDIA GeForce RTX 5090 vGPU", "NVIDIA H100"])
def test_only_target_device_can_pass(tmp_path, device):
    fixture(tmp_path, device=device)
    text = render(tmp_path)
    assert "**UNVERIFIED**" in text and "**BLOCKED**" in text and "not a verified NVIDIA GeForce RTX 5090" in text


@pytest.mark.parametrize("cc,eligible", [("12.0", True), (None, False), ([10, 0], False), ("12.1", False)])
def test_compute_capability_and_untimed_phases(tmp_path, cc, eligible):
    fixture(tmp_path)
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    write(tmp_path / "evidence.json", evidence | {"compute_capability": cc})
    phases = [dict(phase=f"decoder_step:{i}", host_ms=1, stream_ms=3) for i in range(2)]
    write(tmp_path / "phases.jsonl", [dict(mode="reference", clip_id="0", phases=phases)])
    text = render(tmp_path)
    assert ("**HIT**" in text) == eligible
    assert ("**COMPLETE**" in text) == eligible
    assert "<code>decoder_step</code> | 1 | 2.000 | 6.000" in text
    assert "32/32; 160/160" in text


def test_incomplete_or_inconsistent_evidence(tmp_path):
    rows, replay = fixture(tmp_path)
    rows[2]["revision"] = "stale"
    rows[-1]["normalized_reference"] = "other reference"
    write(tmp_path / "timings.jsonl", rows[1:])
    replay[-1]["forced"] = False
    write(tmp_path / "replay.jsonl", replay[1:])
    write(tmp_path / "trace-full.json", json.loads((tmp_path / "trace-layerwise.json").read_text()))
    text = render(tmp_path)
    assert "**UNVERIFIED**" in text and "**BLOCKED**" in text
    for reason in ("full timing incomplete", "timing identity mismatch", "inconsistent normalized references",
                   "full launch proof missing or invalid", "full replay incomplete", "inconsistent forced-prefix flags"):
        assert reason in text


def test_goals_are_separate(tmp_path):
    fixture(tmp_path)
    evidence = json.loads((tmp_path / "evidence.json").read_text())
    evidence["matched"] = False
    write(tmp_path / "evidence.json", evidence)
    text = render(tmp_path)
    assert "**UNVERIFIED**" in text and "**COMPLETE**" in text


@pytest.mark.parametrize("patch", [{"steps": 0}, {"kernels": 1}, {"launches_per_step": [0, 2]},
                                    {"launches_per_step": [2, 2], "kernels": 4}, {"binary_sha256": "other"},
                                    {"status": "FAIL"}, {"mode": "layerwise"}, {"scope": "fixture"},
                                    {"scope": None}, {"selections": 4}])
def test_bad_trace_never_promoted(patch):
    trace = dict(IDENTITY, mode="full", steps=2, kernels=2, launches_per_step=1, status="PASS", scope="transcription")
    assert r.launch_summary(trace, "full", IDENTITY)[1]
    assert not r.launch_summary(trace | patch, "full", IDENTITY)[1]


def test_budget_subtracts_before_median_and_counts_only_cached_steps():
    reference = {"a": {i: dict(latency_ms=ms, cached_ms=cached, selected_ids=[4, 5, 50257])
                       for i, (ms, cached) in enumerate([(100, 99), (1000, 900), (100, 1)])}}
    external = {"a": {i: dict(latency_ms=125) for i in range(3)}}
    text = r.speed_budget(reference, external, 1000, True)
    assert "0.80 × faster-whisper median = 100.000" in text
    assert "| 99.000 | -1.000 |" in text  # not median(ms) - median(cached) = 1
    assert "| 102.695 | +2.695 |" in text  # positions 4 and 5 only


@pytest.mark.parametrize("patch", [{"latency_ms": float("nan")}, {"duration_s": 31}, {"cached_ms": -1},
                                    {"rep": True}, {"mode": "unknown"}, {"tokens": "many"}])
def test_bad_input_stops_regeneration(tmp_path, patch):
    rows, _ = fixture(tmp_path, n=1)
    write(tmp_path / "timings.jsonl", [rows[0] | patch])
    with pytest.raises(ValueError, match="timings.jsonl:1"):
        render(tmp_path)
    write(tmp_path / "timings.jsonl", rows[:1] * 2)
    with pytest.raises(ValueError, match="duplicate pass"):
        render(tmp_path)
