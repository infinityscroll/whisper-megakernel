"""Supplementary WAVE reader design: synthetic ledgers only, no ASR timing."""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
from itertools import groupby, permutations
import json
from pathlib import Path

import numpy as np
import pytest

from experiments.input import recordings, study
from whisper_pcm import Wave16
from wmk.contract import ROOT, read_json, sha


def test_lossless_conversion(tmp_path):
    x = np.array([-32768, -1, 0, 1, 32767], dtype=np.float32) / 32768
    _, payload = recordings.wav(x)
    p = tmp_path / "signal.wav"
    p.write_bytes(payload)

    @dataclass
    class Result:
        timings_ms: dict
        text: str = "fixture"
        truncated: bool = False

    class Engine:
        def transcribe_result(self, pcm, profile):
            assert not profile and pcm.tobytes() == x.tobytes()
            return Result({"file_read": 0})

    engine = Wave16(Engine())
    response = engine.transcribe_file_result(p)
    assert response.timings_ms["total"] >= response.timings_ms["file_read"] > 0
    assert engine.transcribe_file(p) == "fixture"
    p.write_bytes(b"unsupported")
    with pytest.raises(ValueError, match="canonical"):
        engine.transcribe_file_result(p)
    with pytest.raises(ValueError, match="lossy"):
        recordings.wav(np.array([1 / 7], dtype=np.float32))


def test_schedule_is_balanced_by_speaker():
    ids = [str(i) for i in range(32)]
    rows = list(study.schedule(ids, False))
    assert rows == list(study.schedule(ids[::-1], False))
    assert Counter(x["stage"] for x in rows) == {"timed": 1344, "cold": 4, "warmup": 448}
    launches = [r["mode"] for r in rows if r["stage"] == "cold"]
    assert launches[:2] == launches[3:1:-1] and set(launches) == {study.BASE, study.STOCK}
    for visit, group in groupby(rows, key=lambda r: r["visit"]):
        last = "fresh"
        for seq, r in enumerate(group):
            assert r["sequence"] == seq and r["predecessor"] == last and visit in (0, 1)
            last = r["reader"]
    for key in ids:
        for scope in study.SCOPES:
            actual = [
                r["reader"]
                for r in rows
                if r["stage"] == "timed" and r["clip_id"] == key and r["input"] == scope
            ]
            n = 3 if scope == "wav" else 2
            chunks = Counter(tuple(actual[i : i + n]) for i in range(0, len(actual), n))
            assert set(chunks.values()) == {1 if scope == "wav" else 3}
            assert set(chunks) == set(
                permutations({study.BASE, study.STOCK} | ({study.WAVE} if scope == "wav" else set()))
            )
    with pytest.raises(ValueError):
        list(study.schedule(ids + ["0"], False))


def test_wrong_archive_rejected_before_parsing(tmp_path):
    path = tmp_path / "fake.tar.gz"
    path.write_bytes(b"not a tar archive")
    with pytest.raises(ValueError, match="archive mismatch"):
        recordings.archive(path)


def test_reader_and_identity_rejection():
    # Construct requests from the shape of a real archived public debug log.
    # Replace intervals and format metadata; no resulting value is an ASR measurement.
    folder = ROOT / "results/live/board-b/release-debug"
    if not folder.is_dir():
        pytest.skip("requires debug receipts in the full checkout")
    proof = read_json(folder / "qualification.json")
    raw = [json.loads(s) for s in (folder / "debug.jsonl").read_text().splitlines()]
    clips = {
        k: dict(row, pcm_sha256="c" * 64, wav_sha256="e" * 64)
        for k, row in study.cp.cases("debug").items()
    }

    def make(job):
        record = deepcopy(
            next(r for r in raw if all(r[k] == job[k] for k in ("mode", "clip_id", "stage", "scope")))
        )
        record.update(job)
        record.update(
            clip_sha256=clips[job["clip_id"]]["wav_sha256" if job["input"] == "wav" else "sha256"],
            pcm_sha256="c" * 64,
            start_ns=job["sequence"] * 10000000 + 1,
            end_ns=job["sequence"] * 10000000 + 1000001,
            latency_ms=1.0,
        )
        return record

    audit = study.Audit(proof, clips, clips, True)
    for job in study.schedule(clips, True):
        row = make(job)
        audit.add(job, row)
    report = audit.summary()
    assert len(report["comparisons"]) == 5 and report["reader_gate"] is None
    job = next(q for q in study.schedule(clips, True) if q["reader"] == study.WAVE)
    for changes in (
        {"mode": study.STOCK},
        {"reader": study.BASE},
        {"clip_sha256": "0" * 64},
        {"latency_ms": 99},
        {"after": dict(used_mib=40000)},
    ):
        with pytest.raises(ValueError):
            study.Audit(proof, clips, clips, True).add(job, dict(make(job), **changes))
    assert sha(recordings.PROTOCOL) == recordings.REGISTERED
