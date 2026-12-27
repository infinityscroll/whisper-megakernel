"""Small in-memory archives only; these tests never fetch or decode the corpus."""

import hashlib
import io
import json
import tarfile
import wave
from collections import Counter

import pytest

from wmk import data


def test_frozen_pilot():
    manifest = json.loads(data.MANIFEST.read_text())
    rows = manifest["clips"]
    assert manifest == data._manifest(rows)
    assert (manifest["sample_rate_hz"], manifest["channels"]) == (16000, 1)
    assert Counter(r["split"] for r in rows) == {"test": 32, "calibration": 1, "debug": 2, "edge": 2}
    real = [r for r in rows if r["split"] != "edge"]
    assert len({r["speaker"] for r in real}) == 35
    assert [r["id"] for r in real if r["split"] != "test"] == [
        "84-121123-0026", "174-84280-0009", "1673-143396-0006",
    ]
    for row in real:
        assert row["source"] == ("test-clean" if row["split"] == "test" else "dev-clean")
        assert row["speaker"] == row["id"].split("-")[0]
        assert row["file"] == f"audio/{row['id']}.flac"
        assert 0 < row["duration_s"] == row["samples"] / 16000 <= 30
        assert row["text"] and row["license"] == "CC-BY-4.0"
        assert len(bytes.fromhex(row["sha256"])) == 32


def test_generated_edges_match_frozen_wav_bytes():
    rows = json.loads(data.MANIFEST.read_text())["clips"]
    for row, raw in data._edges():
        assert row in rows and row["split"] == "edge" and not row["text"]
        with wave.open(io.BytesIO(raw)) as wav:
            assert (wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) == (1, 16000, 2)
            samples = wav.getnframes()
            pcm = wav.readframes(samples)
        if row["id"] == "silence":
            assert samples == 16000 and not any(pcm)
        else:
            assert row["id"] == "near30" and samples == 479999 and any(pcm[-2:])


def _header(seconds):
    # Just STREAMINFO; no decoder is involved in fixture selection.
    packed = (16000 << 44) | (15 << 36) | (seconds * 16000)
    return b"fLaC\x80\x00\x00\x22" + bytes(10) + packed.to_bytes(8) + bytes(16)


def _archive(source, reverse=False):
    speakers = range(1, 5) if source == "dev-clean" else range(100, 134)
    members = [("../../escape.flac", b"bad"), (f"LibriSpeech/{source}/1/7/2-7-0000.flac", b"bad")]
    for speaker in speakers:
        prefix = f"LibriSpeech/{source}/{speaker}/7/{speaker}-7"
        lines = []
        for i, seconds in enumerate((3, 12, 30, 31)):
            members.append((f"{prefix}-{i:04d}.flac", _header(seconds)))
            lines.append(f"{speaker}-7-{i:04d} A BOOK\n")
        members.append((prefix + ".trans.txt", "".join(lines).encode()))
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        link = tarfile.TarInfo(f"LibriSpeech/{source}/1/7/1-7-0009.flac")
        link.type, link.linkname = tarfile.SYMTYPE, "../../escape.flac"
        tar.addfile(link)
        for name, payload in reversed(members) if reverse else members:
            member = tarfile.TarInfo(name)
            member.size = len(payload)
            tar.addfile(member, io.BytesIO(payload))
    return buf.getvalue()


def test_freeze_is_order_independent_and_respects_window():
    for source in data.ARCHIVES:
        ids = data._select(io.BytesIO(_archive(source)), source)
        assert ids == data._select(io.BytesIO(_archive(source, reverse=True)), source)
        assert not any(uid.endswith("-0003") for uid, _ in ids)
        assert len({uid.split("-")[0] for uid, _ in ids}) == (3 if source == "dev-clean" else 32)
    with pytest.raises(ValueError, match="STREAMINFO"):
        data._samples(b"not a FLAC")
    with pytest.raises(ValueError, match="known length"):
        data._samples(_header(0))


def test_offline_freeze_retrieve_and_corruption(tmp_path, monkeypatch):
    downloads = {}
    for source, spec in data.ARCHIVES.items():
        blob = _archive(source)
        downloads[spec["url"]] = blob
        (tmp_path / f"{source}.tar.gz").write_bytes(blob)
        monkeypatch.setitem(spec, "sha256", hashlib.sha256(blob).hexdigest())
        monkeypatch.setitem(spec, "bytes", len(blob))
    monkeypatch.setattr(data, "urlopen", lambda url, timeout: io.BytesIO(downloads.pop(url)))
    manifest = tmp_path / "manifest.json"
    expected = data.prepare(tmp_path / "first", manifest, archives=tmp_path, freeze=True)
    monkeypatch.setattr(data, "_select", lambda *_: pytest.fail("unexpected re-selection"))
    root = tmp_path / "second"
    assert data.prepare(root, manifest) == expected and not downloads
    assert data.prepare(root, manifest) == expected  # verified cache, no more downloads
    path = root / expected["clips"][0]["file"]
    path.write_bytes(b"damaged")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        data.prepare(root, manifest)
    assert path.read_bytes() == b"damaged"  # no silent replacement
    dev = tmp_path / "dev-clean.tar.gz"
    dev.write_bytes(bytes(dev.stat().st_size))
    with pytest.raises(ValueError, match="archive SHA-256 mismatch"):
        data.prepare(tmp_path / "third", manifest, archives=tmp_path)
    dev.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="archive size mismatch"):
        data.prepare(tmp_path / "third", manifest, archives=tmp_path)


@pytest.mark.parametrize("field,value", [("file", "../stray.flac"), ("source", "test-clean"), ("duration_s", 31)])
def test_reject_invalid_manifest_before_access(tmp_path, monkeypatch, field, value):
    monkeypatch.setattr(data, "urlopen", lambda *_a, **_kw: pytest.fail("unexpected download"))
    document = json.loads(data.MANIFEST.read_text())
    document["clips"][0][field] = value
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="invalid"):
        data.prepare(tmp_path, path)
