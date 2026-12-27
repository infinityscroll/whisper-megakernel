"""Fetch the frozen one-window LibriSpeech pilot, or explicitly select it anew."""

import argparse
import hashlib
import io
import json
import os
import re
import struct
import tarfile
import tempfile
import wave
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from urllib.request import urlopen


MANIFEST = Path(__file__).resolve().parents[2] / "manifests/audio.json"
RATE = 16_000
SEED = 20250625
BASE = "https://www.openslr.org/resources/12/"
ARCHIVES = {
    "dev-clean": {
        "url": BASE + "dev-clean.tar.gz",
        "bytes": 337926286,
        "md5": "42e2234ba48799c1f50f24a7926300a1",
        "sha256": "76f87d090650617fca0cac8f88b9416e0ebf80350acb97b343a85fa903728ab3",
    },
    "test-clean": {
        "url": BASE + "test-clean.tar.gz",
        "bytes": 346663984,
        "md5": "32fa31d27d2e1cad72775fee3f4849a9",
        "sha256": "39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23",
    },
}
# Split, number of new speakers, inclusive duration bounds in seconds.
PLAN = {
    "dev-clean": [("calibration", 1, 12, 30), ("debug", 1, 2, 5), ("debug", 1, 12, 30)],
    "test-clean": [("test", 32, 0, 30)],
}


@contextmanager
def _verified_archive(source, archives):
    """Verify before parsing. Keep at most one temporary archive, never a full tree."""
    spec = ARCHIVES[source]
    local = archives / f"{source}.tar.gz" if archives is not None else None
    with (local.open("rb") if local else tempfile.TemporaryFile()) as stream:
        if local is None:
            print(f"Fetching {spec['url']}", flush=True)
            with urlopen(spec["url"], timeout=60) as response:
                while block := response.read(1 << 20):
                    if stream.tell() + len(block) > spec["bytes"]:
                        raise ValueError(f"{source} exceeds pinned size")
                    stream.write(block)
        if stream.seek(0, os.SEEK_END) != spec["bytes"]:
            raise ValueError(f"{source} archive size mismatch")
        stream.seek(0)
        if hashlib.file_digest(stream, "sha256").hexdigest() != spec["sha256"]:
            raise ValueError(f"{source} archive SHA-256 mismatch")
        yield stream


def _members(stream, source):
    # Only read regular files in the canonical speaker/chapter layout. Never unpack paths.
    layout = re.compile(
        rf"LibriSpeech/{source}/([0-9]+)/([0-9]+)/"
        r"(\1-\2(?:-[0-9]{4}\.flac|\.trans\.txt))"
    )
    stream.seek(0)
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            match = layout.fullmatch(member.name)
            if member.isfile() and match:
                if member.size > 8 << 20:
                    raise ValueError(f"oversize member: {member.name}")
                with archive.extractfile(member) as data:
                    yield match[3], data


def _samples(header):
    # FLAC's first metadata block is STREAMINFO. Read its packed format and 36-bit count.
    if (len(header) < 42 or header[:4] != b"fLaC" or header[4] & 0x7F
            or int.from_bytes(header[5:8]) != 34):
        raise ValueError("missing FLAC STREAMINFO")
    packed = int.from_bytes(header[18:26])
    rate = packed >> 44
    channels = 1 + ((packed >> 41) & 7)
    bits = 1 + ((packed >> 36) & 31)
    count = packed & ((1 << 36) - 1)
    if (rate, channels, bits) != (RATE, 1, 16) or not count:
        raise ValueError("expected mono 16 kHz 16-bit FLAC with known length")
    return count


def _rank(key):
    return hashlib.sha256(f"{SEED}/{key}".encode("ascii")).digest(), key


def _select(stream, source):
    lengths = {name.removesuffix(".flac"): _samples(data.read(42))
               for name, data in _members(stream, source) if name.endswith(".flac")}
    taken = set()
    selection = []
    for split, count, lo, hi in PLAN[source]:
        eligible = defaultdict(list)
        for uid, samples in lengths.items():
            speaker = uid.split("-")[0]
            if speaker not in taken and lo * RATE <= samples <= hi * RATE:
                eligible[speaker].append(uid)
        if len(eligible) < count:
            raise ValueError(f"insufficient distinct speakers for {split}")
        for speaker in sorted(eligible, key=_rank)[:count]:
            taken.add(speaker)
            selection.append((min(eligible[speaker], key=_rank), split))
    return selection


def _filename(uid):
    if uid in ("silence", "near30"):
        return f"audio/{uid}.wav"
    if not re.fullmatch(r"[0-9]+-[0-9]+-[0-9]{4}", uid):
        raise ValueError(f"illegal clip ID: {uid}")
    return f"audio/{uid}.flac"


def _clip(uid, split, source, samples, text, payload):
    row = {
        "id": uid, "split": split, "source": source,
        "speaker": "synthetic" if split == "edge" else uid.split("-")[0],
        "file": _filename(uid), "samples": samples, "duration_s": samples / RATE,
        "sha256": hashlib.sha256(payload).hexdigest(), "text": text,
        "license": "MIT" if split == "edge" else "CC-BY-4.0",
    }
    return row, payload


def _speech(stream, source, selection):
    ids = {uid for uid, _ in selection}
    audio, transcripts = {}, {}
    for name, data in _members(stream, source):
        if name.endswith(".trans.txt"):
            for line in data.read().decode("utf-8").splitlines():
                uid, text = line.split(" ", 1)
                if uid in ids:
                    transcripts[uid] = text
        elif (uid := name.removesuffix(".flac")) in ids:
            audio[uid] = data.read()
    for uid, split in selection:
        if uid not in audio or not transcripts.get(uid):
            raise ValueError(f"missing speech or transcript for {uid}")
        yield _clip(uid, split, source, _samples(audio[uid]), transcripts[uid], audio[uid])


def _edges():
    # 100 ms of a 250 Hz triangle at the end of each second, including the final one.
    cycle = b"".join(struct.pack("<h", 256 * (abs(i - 32) - 16)) for i in range(64))
    second = bytes(2 * 14_400) + cycle * 25
    for uid, pcm in [("silence", bytes(2 * RATE)), ("near30", (second * 30)[:-2])]:
        payload = io.BytesIO()
        with wave.open(payload, "wb") as wav:
            wav.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
            wav.writeframes(pcm)
        yield _clip(uid, "edge", "generated", len(pcm) // 2, "", payload.getvalue())


def _manifest(clips):
    counts = Counter(row["split"] for row in clips)
    if counts != {"calibration": 1, "debug": 2, "test": 32, "edge": 2}:
        raise ValueError(f"wrong pilot composition: {counts}")
    if len({row["speaker"] for row in clips if row["split"] != "edge"}) != 35:
        raise ValueError("LibriSpeech speakers must be disjoint")
    for row in clips:
        uid, split, n = row["id"], row["split"], row["samples"]
        source = {"edge": "generated", "test": "test-clean"}.get(split, "dev-clean")
        speaker = "synthetic" if split == "edge" else uid.split("-")[0]
        if row["source"] != source or row["speaker"] != speaker or row["file"] != _filename(uid):
            raise ValueError(f"invalid source, speaker or path: {uid}")
        if not 0 < n <= RATE * 30 or row["duration_s"] != n / RATE:
            raise ValueError(f"invalid duration: {uid}")
    return {
        "schema": "wmk.audio.v1", "seed": SEED, "sample_rate_hz": RATE, "channels": 1,
        "librispeech": "LibriSpeech (c) 2014 by Vassil Panayotov, https://www.openslr.org/12/",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "md5sum_url": BASE + "md5sum.txt", "archives": ARCHIVES, "clips": clips,
    }


def _cached(root, row):
    path = root / row["file"]
    if path.is_symlink():
        raise ValueError(f"refusing symlink: {path}")
    if not path.exists():
        return False
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != row["sha256"]:
            raise ValueError(f"SHA-256 mismatch; move {path} aside and retry")
    return True


def prepare(root: Path, manifest: Path = MANIFEST, *, archives: Path | None = None,
            freeze: bool = False) -> dict:
    """Return verified manifest; re-rank speakers only when explicitly freezing."""
    frozen = None if freeze else json.loads(manifest.read_text(encoding="utf-8"))
    if not freeze and frozen != _manifest(frozen["clips"]):
        raise ValueError("unexpected frozen manifest metadata")
    items = []
    for source in ARCHIVES:
        rows = [] if freeze else [r for r in frozen["clips"] if r["source"] == source]
        if rows and all(_cached(root, row) for row in rows):
            items.extend((row, None) for row in rows)
            continue
        with _verified_archive(source, archives) as stream:
            selection = _select(stream, source) if freeze else [(r["id"], r["split"]) for r in rows]
            items.extend(_speech(stream, source, selection))
    items.extend(_edges())
    result = _manifest([row for row, _ in items])
    if not freeze and result != frozen:
        raise ValueError("retrieved data differs from the frozen manifest")
    (root / "audio").mkdir(parents=True, exist_ok=True)
    for row, payload in items:
        if payload is not None and not _cached(root, row):
            with (root / row["file"]).open("xb") as f:
                f.write(payload)
            _cached(root, row)
    if freeze:
        manifest.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", action="store_true", help="reselect and replace manifests/audio.json")
    parser.add_argument("--archives", type=Path, help="read original *.tar.gz files here instead of downloading")
    args = parser.parse_args()
    root = Path(os.environ.get("WMK_DATA", ".data"))
    result = prepare(root, archives=args.archives, freeze=args.freeze)
    print(f"Verified {len(result['clips'])} clips in {root / 'audio'} against {MANIFEST}")


if __name__ == "__main__":
    main()
