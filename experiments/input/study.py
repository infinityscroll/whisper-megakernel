"""Fresh PRO-only file-reader check. Original W9 code, plan and release data are read-only."""

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import permutations, zip_longest
import json
import os
from pathlib import Path
from random import Random
import subprocess
import sys
from time import perf_counter_ns

import whisper_pcm
from bench import client_plan as cp, client_report as report, client_study as controller, client_worker
from bench.isolated import emit
from wmk.contract import read_json, sha, write_json

if __package__:
    from . import recordings
else:
    import recordings

P = recordings.SPEC
BASE, STOCK, WAVE = "wmk-openai", cp.STOCK, "checked-wav"
SCOPES = ("wav", "flac", "pcm")
PAIRS = [
    ("wav", WAVE, BASE),
    ("wav", WAVE, STOCK),
    ("wav", BASE, STOCK),
    ("flac", BASE, STOCK),
    ("pcm", BASE, STOCK),
]
HERE = Path(__file__).resolve().parent
FIRST = "174-84280-0009"
require = cp.require


def receipt(split, roster, debug, proof):
    cp.check_manifest()
    live = proof["live"]
    require(
        sha(recordings.PROTOCOL) == recordings.REGISTERED
        and sha(cp.MANIFEST) == P["base_protocol_sha256"]
        and live["role"] == "development"
        and live["device"] == P["device"]
        and live["binary_sha256"] == P["binary_sha256"]
        and live["revision"] == P["binary_owner"]
        and live["preset"] == "ordered"
        and proof["application"] == P["application"] == "short",
        "different application or protocol",
    )
    require(read_json(roster)["split"] == split and read_json(debug)["split"] == "debug", "wrong roster")
    require(len(read_json(roster)["clips"]) == (2 if split == "debug" else 32), "incomplete cohort")
    if split != "debug":
        require(
            split == P["source"] and sha(roster) == sha(recordings.ROSTER), "wrong independent roster"
        )
    return dict(
        split=split,
        roster_sha256=sha(roster),
        debug_sha256=sha(debug),
        protocol=recordings.REGISTERED,
        binary=live["binary_sha256"],
        owner=live["revision"],
        code={
            p.name: sha(p)
            for p in [Path(__file__), Path(recordings.__file__), Path(whisper_pcm.__file__)]
        },
        client_sources=controller.sources(),
    )


def schedule(ids, smoke):
    # Actual requests, not setup, are balanced. Swap worker launch order across processes.
    ids = sorted(ids)
    require(len(ids) == len(set(ids)) == (2 if smoke else P["speakers"]), "wrong roster size")
    seed = P["order_seed"]
    launch = [BASE, STOCK]
    Random(seed).shuffle(launch)
    for visit in range(1 if smoke else P["process_repeats"]):
        rng = Random(seed + visit)
        order = launch if visit == 0 else launch[::-1]
        previous = "fresh"
        serial = 0
        for mode in order:
            yield dict(
                visit=visit,
                sequence=serial,
                mode=mode,
                reader=mode,
                clip_id=FIRST,
                input="flac",
                scope="file",
                stage="cold",
                rep=None,
                predecessor=previous,
            )
            serial += 1
            previous = mode
        clips = ids.copy()
        rng.shuffle(clips)
        for cid in clips:
            boundaries = list(SCOPES)
            rng.shuffle(boundaries)
            for boundary in boundaries:
                group = [WAVE, BASE, STOCK] if boundary == "wav" else [BASE, STOCK]
                warmup = group.copy()
                rng.shuffle(warmup)
                if boundary == "wav":
                    all_orders = list(permutations(group))
                    Random(f"{seed}/{cid}").shuffle(all_orders)
                    timed = all_orders[3 * visit : 3 * visit + 3]
                else:
                    first = (ids.index(cid) + (boundary == "pcm") + visit) % 2
                    timed = [group if (r + first) % 2 == 0 else group[::-1] for r in range(3)]
                for rep, sequence in enumerate([warmup, *(timed[:1] if smoke else timed)], -1):
                    for reader in sequence:
                        yield dict(
                            visit=visit,
                            sequence=serial,
                            mode=STOCK if reader == STOCK else BASE,
                            reader=reader,
                            clip_id=cid,
                            input=boundary,
                            scope="pcm" if boundary == "pcm" else "file",
                            stage="warmup" if rep < 0 else "timed",
                            rep=rep,
                            predecessor=previous,
                        )
                        serial += 1
                        previous = reader


def run_worker(mode):
    engine, sync, metadata = client_worker.initialize(mode)
    fast = whisper_pcm.Wave16(engine) if mode == BASE else None
    emit(metadata)
    for line in sys.stdin:
        request = json.loads(line)
        require(
            request["mode"] == mode and sha(request["path"]) == request["clip_sha256"],
            "input or worker drift",
        )
        use = request["reader"] == WAVE
        if use:
            require(
                mode == BASE and request["input"] == "wav" and request["scope"] == "file",
                "bad fast path",
            )
        result = client_worker.invoke(mode, fast if use else engine, sync, request)
        emit(dict(result, reader=WAVE if use else mode))


class Audit:
    def __init__(self, proof, debug, cohort, smoke):
        self.proof, self.debug, self.cohort, self.smoke = proof, debug, cohort, smoke
        self.signatures, self.names, self.cold = {}, {}, []
        self.log = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        self.end = 0
        self.predecessors = Counter()

    def add(self, job, r):
        require(
            r and all(r[k] == v for k, v in job.items()) and not r.get("error") and "phases" not in r,
            "wrong schedule or instrumented response",
        )
        cid, mode, reader = r["clip_id"], r["mode"], r["reader"]
        clip = self.debug[cid] if r["stage"] == "cold" else self.cohort[cid]
        expected = clip["wav_sha256" if r["input"] == "wav" else "sha256"]
        require(
            r["clip_sha256"] == expected
            and r["reference"] == clip["text"]
            and r["normalized_reference"].strip()
            and self.names.setdefault(cid, r["normalized_reference"]) == r["normalized_reference"]
            and r["pcm_sha256"] == clip["pcm_sha256"],
            "changed source or reference",
        )
        require(
            self.end <= r["start_ns"] < r["end_ns"]
            and r["latency_ms"] == (r["end_ns"] - r["start_ns"]) / 1e6
            and 0 < r["latency_ms"] <= 60_000,
            "bad timer or overlap",
        )
        self.end = r["end_ns"]
        o = r["output"]
        cp.check_output(mode, o, selected_app="short")
        require(o["truncated"] is not True, "incomplete decode")
        if mode == BASE and cid in self.proof["oracle"]:
            require(
                [o["text"], o["selected_ids"], o["stop_reason"]] == self.proof["oracle"][cid],
                "debug oracle mismatch",
            )
        key = (mode, cid)
        signature = [
            o["output_ids"],
            o["selected_ids"],
            o["text"],
            r["normalized_text"],
            o["stop_reason"],
        ]
        require(
            self.signatures.setdefault(key, signature) == signature,
            "IDs, text or stop changed across readers, formats or visits",
        )
        for point in (r["before"], r["after"]):
            require(0 <= point["used_mib"] < report.BUDGET_MIB, "memory limit")
            if r["stage"] != "cold":
                require(
                    point["compute_processes"] == 2 and min(point["sm_mhz"], point["mem_mhz"]) > 0,
                    "wrong tenancy or clocks",
                )
        if r["stage"] == "cold":
            report.check_startup(r, self.proof)
            self.cold.append(
                dict(
                    worker=mode,
                    visit=r["visit"],
                    spawn_to_first_ms=r["spawn_to_first_ms"],
                    init_ms=r["worker"]["init_ms"],
                    first_file_ms=r["latency_ms"],
                )
            )
        if r["stage"] == "timed":
            self.predecessors[r["predecessor"] + " -> " + reader] += 1
            self.log[r["input"]][reader][cid].append(r)

    def summary(self):
        comparisons = []
        for scope, a, b in PAIRS:
            for who in (a, b):
                group = self.log[scope][who]
                require(
                    group.keys() == self.cohort.keys()
                    and all(len(v) == (1 if self.smoke else 6) for v in group.values()),
                    "missing pair or visit",
                )
            item = report.contrast(
                (scope, a, b), self.log[scope], self.cohort, "debug" if self.smoke else "input-check"
            )
            comparisons.append(item)
        first = comparisons[0]
        require(
            first["disagreements"] == dict(text=0, output_ids=0, normalized_text=0),
            "reader changes recognition",
        )
        if not self.smoke:
            require(
                all(c["thermal_and_clocks_matched"] for c in comparisons),
                "thermal or clock difference: retain results, no claim",
            )
        return dict(
            comparisons=comparisons,
            cold=self.cold,
            predecessors=dict(self.predecessors),
            reader_gate=(
                None
                if self.smoke
                else bool(first["reduction"] >= 0.01 and first["reduction_ci95"][0] > 0)
            ),
            scope="Independent PRO reader experiment only. Not the desktop comparison or a change to W9 fusion.",
        )


def review(out):
    state = read_json(out / "evidence.json")
    require(
        state["status"] == "COMPLETE"
        and state["raw"] == sha(out / "requests.jsonl")
        and state["proof"] == sha(out / "qualification.json"),
        "partial or mixed run",
    )
    proof = read_json(out / "qualification.json")
    paths = out / "roster.json", out / "debug.json"
    manifest = receipt(state["split"], *paths, proof)
    require(manifest == state["manifest"], "changed reader or W9 sources")
    corpus, debug = ({r["id"]: r for r in read_json(p)["clips"]} for p in paths)
    smoke = state["split"] == "debug"
    audit = Audit(proof, debug, corpus, smoke)
    with (out / "requests.jsonl").open() as records:
        for job, line in zip_longest(schedule(corpus, smoke), records):
            require(job is not None and line is not None, "truncated or extra log")
            audit.add(job, json.loads(line))
    actual = audit.summary()
    require(
        actual == read_json(out / "summary.json") and sha(out / "summary.json") == state["summary"],
        "report drift",
    )
    return actual


def measure(out, folder, debug_dir, proof, debug, cohort, smoke):
    from whisper.normalizers import EnglishTextNormalizer

    monitor, normal = controller.Monitor(P["device"]), EnglishTextNormalizer()
    audit = Audit(proof, debug, cohort, smoke)
    with (out / "requests.jsonl").open("x", buffering=1) as log:
        from itertools import groupby

        for visit, jobs in groupby(schedule(cohort, smoke), key=lambda j: j["visit"]):
            with controller.workers() as active:
                for job in jobs:
                    mode, cid = job["mode"], job["clip_id"]
                    cold = job["stage"] == "cold"
                    clip = debug[cid] if cold else cohort[cid]
                    wav = job["input"] == "wav"
                    path = (debug_dir if cold else folder) / clip["wav" if wav else "file"]
                    h = clip["wav_sha256" if wav else "sha256"]
                    extra = {}
                    before = monitor.sample()
                    if cold:
                        start = perf_counter_ns()
                        proc = active[mode] = subprocess.Popen(
                            [sys.executable, "-B", "-u", str(Path(__file__).resolve()), "worker", mode],
                            stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE,
                            text=True,
                            bufsize=1,
                        )
                        extra["worker"] = controller.exchange(proc, mode)
                    response = controller.exchange(
                        active[mode],
                        mode,
                        dict(job, path=str(path), clip_sha256=h, pcm_sha256=clip["pcm_sha256"]),
                    )
                    after = monitor.sample()
                    if cold:
                        extra["spawn_to_first_ms"] = (response["end_ns"] - start) / 1e6
                    r = {
                        **job,
                        "pcm_sha256": clip["pcm_sha256"],
                        **response,
                        **extra,
                        "before": before,
                        "after": after,
                        "clip_sha256": h,
                        "reference": clip["text"],
                        "normalized_reference": normal(clip["text"]),
                        "normalized_text": normal(response["output"]["text"]),
                    }
                    print(json.dumps(r, allow_nan=False), file=log)
                    audit.add(job, r)
            print("complete visit", visit, flush=True)
    return audit.summary()


def run(args):
    from shutil import copyfile

    out, debug, smoke = args.out.resolve(), args.debug.resolve(), args.command == "smoke"
    out.mkdir(parents=True, exist_ok=False)
    state = dict(
        status="INCOMPLETE",
        split="debug" if smoke else P["source"],
        start=datetime.now(timezone.utc).isoformat(),
    )
    try:
        require(
            os.environ["WMK_CLIENT_PLAN"] == "short" and os.environ["WMK_ROLE"] == "development",
            "not a short PRO worker",
        )
        if not smoke:
            require(
                args.prior is not None and args.cohort is not None,
                "smoke and independent roster required",
            )
            review(args.prior)
            require(
                read_json(args.prior / "evidence.json")["split"] == "debug", "not an eligible smoke run"
            )
            state["prior_sha256"] = sha(args.prior / "evidence.json")
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "bench.client_study",
                "_qualify-pro",
                "--run",
                str(args.run.resolve()),
                "--out",
                str(out),
            ],
            check=True,
            timeout=480,
        )
        proof = read_json(out / "qualification.json")
        state["proof"] = sha(out / "qualification.json")
        folder = debug if smoke else args.cohort.resolve()
        copyfile(debug / "roster.json", out / "debug.json")
        copyfile(folder / "roster.json", out / "roster.json")
        state["manifest"] = receipt(state["split"], out / "roster.json", out / "debug.json", proof)
        if not smoke:
            require(
                state["prior_sha256"] == sha(args.prior / "evidence.json")
                and state["manifest"]["debug_sha256"]
                == read_json(args.prior / "evidence.json")["manifest"]["debug_sha256"],
                "changed smoke",
            )
        # Keep every decoder import and any potential CUDA context in a short-lived preflight subprocess.
        for stage in sorted({debug, folder}):
            subprocess.run(
                [sys.executable, "-B", str(Path(__file__).resolve()), "pcm", str(stage)],
                check=True,
                timeout=120,
            )
        debug_clips = recordings.verify(debug, read_json(out / "debug.json"))
        cohort = recordings.verify(folder, read_json(out / "roster.json"))
        write_json(out / "evidence.json", state)
        result = measure(out, folder, debug, proof, debug_clips, cohort, smoke)
        write_json(out / "summary.json", result)
        state.update(
            status="COMPLETE",
            raw=sha(out / "requests.jsonl"),
            summary=sha(out / "summary.json"),
            end=datetime.now(timezone.utc).isoformat(),
        )
        write_json(out / "evidence.json", state)
        review(out)
    except BaseException as exc:
        state.update(status="FAILED", error=repr(exc), end=datetime.now(timezone.utc).isoformat())
        write_json(out / "evidence.json", state)
        raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    sub.add_parser("worker").add_argument("mode", choices=(BASE, STOCK))
    sub.add_parser("pcm").add_argument("folder", type=Path)
    sub.add_parser("check").add_argument("out", type=Path)
    for key in ("smoke", "confirm"):
        task = sub.add_parser(key)
        for name in ("run", "out", "debug", "prior", "cohort"):
            task.add_argument("--" + name, required=name in ("run", "out", "debug"), type=Path)
    args = p.parse_args()
    if args.command == "worker":
        run_worker(args.mode)
    elif args.command == "pcm":
        recordings.verify(args.folder, read_json(args.folder / "roster.json"), stock=True)
    elif args.command == "check":
        print(json.dumps(review(args.out), indent=2))
    else:
        run(args)


if __name__ == "__main__":
    main()
