"""Prepare deterministic WAV pairs from public audio. No ASR, device access or study estimates."""

import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
import wave

import numpy as np

from wmk.audio import load_pcm
from wmk.contract import ROOT, clips, read_json, sha, write_json
from wmk.data import RATE, _members, _rank, _samples, _speech
from whisper_pcm import read_native

PROTOCOL = Path(__file__).resolve().with_name("protocol.json")
REGISTERED = "9ca5b45d516f434fbe0b32328fff3407e227de245f04364645982b37fb037ff5"
SPEC = read_json(PROTOCOL)
ROSTER = PROTOCOL.with_name("roster.json")


def require(value, message):
    if not value:
        raise ValueError(message)


def excluded():
    return {
        str(row["speaker"])
        for name in ("audio", "pro-holdout")
        for row in read_json(ROOT / "manifests" / f"{name}.json")["clips"]
    }


def select(stream):
    by_speaker = defaultdict(list)
    banned = excluded()
    for name, f in _members(stream, SPEC["source"]):
        if name.endswith(".flac"):
            speaker = name.split("-")[0]
            if speaker not in banned and _samples(f.read(42)) <= 30 * RATE:
                by_speaker[speaker].append(name[:-5])
    take = sorted(by_speaker, key=_rank)[: SPEC["speakers"]]
    require(len(take) == SPEC["speakers"], "insufficient unused speakers")
    return [(min(by_speaker[speaker], key=_rank), "input-check") for speaker in take]


def wav(pcm):
    """Repack only if all floats are already exact signed-16 multiples."""
    require(
        pcm.ndim == 1 and pcm.dtype == np.float32 and 0 < pcm.size <= RATE * 30,
        "expected one bounded float32 window",
    )
    s16 = (pcm * 32768).astype("<i2")
    raw = s16.tobytes()
    require(
        (s16.astype("<f4") / 32768).tobytes() == pcm.astype("<f4").tobytes(), "lossy WAV conversion"
    )
    b = io.BytesIO()
    with wave.open(b, "wb") as f:
        f.setparams((1, 2, RATE, len(s16), "NONE", "not compressed"))
        f.writeframes(raw)
    return raw, b.getvalue()


def pair(row, data, out):
    require(hashlib.sha256(data).hexdigest() == row["sha256"], "changed FLAC")
    n = _samples(data[:42])
    require(n == row["samples"] and 0 < n <= 480_000, "unexpected length")
    flac = out / (row["id"] + ".flac")
    with flac.open("xb") as f:
        f.write(data)
    x = load_pcm(flac)
    require(len(x) == n, "decoder length mismatch")
    raw, payload = wav(x)
    require(
        hashlib.md5(raw, usedforsecurity=False).digest() == data[26:42], "FLAC PCM checksum mismatch"
    )
    path = flac.with_suffix(".wav")
    with path.open("xb") as f:
        f.write(payload)
    z, name = read_native(path)
    require(name == "wav" and x.tobytes() == z.tobytes() == load_pcm(path).tobytes(), "WAV mismatch")
    return dict(
        row,
        file=flac.name,
        wav=path.name,
        wav_sha256=sha(path),
        pcm_sha256=hashlib.sha256(x.astype("<f4").tobytes()).hexdigest(),
    )


def archive(local=None):
    # Public checksum is checked before the tar reader sees even one header.
    spec = SPEC["archive"]
    src = local.open("rb") if local else urlopen(spec["url"], timeout=90)
    storage = io.BytesIO()
    h = hashlib.sha256()
    with src:
        while data := src.read(1 << 20):
            require(storage.tell() + len(data) <= spec["bytes"], "oversized LibriSpeech archive")
            storage.write(data)
            h.update(data)
    require(
        storage.tell() == spec["bytes"] and h.hexdigest() == spec["sha256"],
        "LibriSpeech archive mismatch",
    )
    storage.seek(0)
    return storage


def verify(folder, manifest, *, stock=False):
    require(sha(PROTOCOL) == REGISTERED == manifest["protocol"], "changed registration")
    rows = manifest["clips"]
    debug = manifest["split"] == "debug"
    expected = 2 if debug else SPEC["speakers"]
    require(len(rows) == len({row["speaker"] for row in rows}) == expected, "wrong speaker count")
    if not debug:
        require(
            manifest["split"] == SPEC["source"]
            and not excluded().intersection(row["speaker"] for row in rows),
            "wrong cohort or overlapping readers",
        )
    for row in rows:
        uid = row["id"]
        require(
            uid.split("-")[0] == row["speaker"]
            and "/" not in uid
            and ".." not in uid
            and row["file"] == uid + ".flac"
            and row["wav"] == uid + ".wav",
            "wrong pair",
        )
        for key, field in (("file", "sha256"), ("wav", "wav_sha256")):
            path = folder / row[key]
            require(sha(path) == row[field], "changed file")
            pcm = load_pcm(path)
            require(
                len(pcm) == row["samples"]
                and hashlib.sha256(pcm.astype("<f4").tobytes()).hexdigest() == row["pcm_sha256"],
                "changed reference PCM",
            )
            if key == "wav":
                other, tag = read_native(path)
                require(tag == "wav" and pcm.tobytes() == other.tobytes(), "wrong RIFF reader")
            if stock:
                from faster_whisper.audio import decode_audio

                require(decode_audio(str(path)).tobytes() == pcm.tobytes(), "stock PCM mismatch")
    return {row["id"]: row for row in rows}


def prepare(args):
    require(sha(PROTOCOL) == REGISTERED, "changed registration")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.split == "debug":
        rows = [pair(row, path.read_bytes(), args.out) for row, path in clips("debug")]
    else:
        with archive(args.archive) as stream:
            rows = [
                pair(row, data, args.out)
                for row, data in _speech(stream, SPEC["source"], select(stream))
            ]
    doc = dict(split=args.split, protocol=REGISTERED, attribution=SPEC["attribution"], clips=rows)
    verify(args.out, doc)
    if args.split != "debug" and ROSTER.exists():
        require(read_json(ROSTER) == doc, "selection changed")
    write_json(args.out / "roster.json", doc)
    print(
        args.split,
        len(rows),
        "readers",
        sum(r["samples"] for r in rows),
        "samples",
        sha(args.out / "roster.json"),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("debug", SPEC["source"]))
    parser.add_argument("--out", required=True, type=Path, help="fresh directory outside the checkout")
    parser.add_argument("--archive", type=Path, help="optional existing test-other.tar.gz")
    prepare(parser.parse_args())
