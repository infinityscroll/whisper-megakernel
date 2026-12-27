"""Regenerate the pilot report from one run. No model or device dependencies."""

import argparse
import html
import json
import math
import re
import shlex
from collections import defaultdict
from pathlib import Path
from statistics import median

import jiwer
import numpy as np

WRAPPER = ("full", "layerwise", "reference")
EXTERNAL = "faster-whisper"
MODES = (*WRAPPER, "openai-decode", "openai-transcribe", EXTERNAL)
POSITIONS = (4, 32, 128, 447)
REPS = range(5)
DRAWS, SEED = 10_000, 20250625
NOT_RUN = "not run"
HIDDEN = "unobservable"


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def literal(value):
    # Transcripts/errors are data, including pipes and embedded newlines.
    text = html.escape(str(value)).replace("|", "&#124;").replace("\n", "\\n").replace("\r", "\\r")
    return f"<code>{text}</code>"


def table(headers, rows):
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows])


def json_file(path):
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return data


def check_timing(row, clip):
    duration, latency = row["duration_s"], row["latency_ms"]
    if not (number(latency) and latency > 0 and number(duration) and 0 < duration <= 30
            and math.isclose(duration, clip["duration_s"], abs_tol=1 / 16000)):
        raise ValueError("invalid latency or manifest duration mismatch")
    for name in ("text", "normalized_text", "normalized_reference"):
        if not isinstance(row[name], str):
            raise ValueError(f"expected string {name}")
    ids, tokens = row.get("selected_ids"), row.get("tokens")
    if ids is not None and (not isinstance(ids, list) or any(type(i) is not int or not 0 <= i < 51866 for i in ids)):
        raise ValueError("invalid selected_ids")
    if tokens is not None and (type(tokens) is not int or tokens < 0):
        raise ValueError("invalid token count")
    if row.get("stop_reason") is not None and not isinstance(row["stop_reason"], str):
        raise ValueError("invalid stop reason")
    for name in ("peak_mib", "cached_ms"):
        value = row.get(name)
        if value is not None and not (number(value) and value >= 0):
            raise ValueError(f"invalid {name}")


def read_samples(path, clips, replay=False):
    """Map (mode, split or position) to clip -> rep -> row, never overwrite duplicates."""
    samples, failures = defaultdict(lambda: defaultdict(dict)), []
    if not path.exists():
        return samples, failures
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if row.get("error") or row.get("status", "PASS") not in ("PASS", "OK"):
                failures.append(f"{path.name}:{line_no} {row.get('mode')} {row.get('clip_id')} "
                                f"rep={row.get('rep')} {row.get('status', 'FAIL')}: {row.get('error', '')}")
                continue
            mode, cid, rep = row["mode"], row["clip_id"], row["rep"]
            clip = clips[cid]
            if "clip_sha256" in row and row["clip_sha256"] != clip["sha256"]:
                raise ValueError("clip checksum mismatch")
            if mode not in (WRAPPER if replay else MODES) or type(rep) is not int or rep not in REPS:
                raise ValueError("unexpected mode or repetition")
            key = clip["split"]
            if replay:
                key = row["position"]
                if (clip["split"] != "debug" or type(key) is not int or key not in POSITIONS
                        or type(row["forced"]) is not bool or not number(row["us"]) or row["us"] <= 0):
                    raise ValueError("invalid debug replay")
            else:
                check_timing(row, clip)
            bucket = samples[mode, key][cid]
            if rep in bucket:
                raise ValueError("duplicate pass")
            bucket[rep] = row
        except (AttributeError, TypeError, KeyError, ValueError) as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
    return samples, failures


def bound(record, evidence):
    return all(evidence.get(k) and record.get(k) == evidence[k] for k in ("device", "revision", "binary_sha256"))


def launch_summary(trace, mode, evidence, clip_hashes=None):
    """Cross-check the parser's compact proof, not a substitute for parsing the raw trace."""
    if not trace:
        return NOT_RUN, False
    if trace.get("scope") != "transcription":
        return "not a transcription proof", False
    if "clip_sha256" in trace and clip_hashes is not None and trace["clip_sha256"] not in clip_hashes:
        return "unknown trace clip", False
    steps, total, counts = (trace.get(k) for k in ("steps", "kernels", "launches_per_step"))
    if (trace.get("mode") != mode or trace.get("status") != "PASS" or trace.get("error") or type(steps) is not int
            or not 1 <= steps < 224 or trace.get("selections", steps + 1) != steps + 1
            or type(total) is not int or total <= 0):
        return "invalid proof", False
    if not isinstance(counts, list):
        counts = [counts] * steps
    if (len(counts) != steps or any(not number(n) or n <= 0 or n != int(n) for n in counts)
            or sum(counts) != total):
        return "inconsistent counts", False
    expected = {"full": 1, "layerwise": 32}.get(mode)
    label = f"{min(counts):g}" if min(counts) == max(counts) else f"{min(counts):g}–{max(counts):g}"
    ok = bound(trace, evidence) and (not expected or all(n == expected for n in counts))
    return f"{label} ({total}/{steps})" + ("" if ok else " unverified"), ok


def passes(sample):
    return [row for reps in sample.values() for row in reps.values()]


def firsts(sample):
    return {cid: reps[min(reps)] for cid, reps in sample.items()}


def clip_medians(sample, field):
    return [median(r[field] for r in reps.values()) for reps in sample.values()]


def coverage(sample, n):
    return f"{len(sample)}/{n}; {len(passes(sample))}/{n * len(REPS)}"


def corpus(rows):
    """Return edit and reference-word counts. Keep utterance boundaries in jiwer."""
    if not rows:
        return 0, 0
    score = jiwer.process_words([r["normalized_reference"] for r in rows], [r["normalized_text"] for r in rows])
    return score.substitutions + score.deletions + score.insertions, score.substitutions + score.deletions + score.hits


def pairs(left, right):
    """Common repetitions within each common clip. A clip is the resampling unit."""
    return [[(left[c][r], right[c][r]) for r in sorted(left[c].keys() & right[c].keys())]
            for c in sorted(left.keys() & right.keys()) if left[c].keys() & right[c].keys()]


def resample(n):
    return np.random.default_rng(SEED).integers(n, size=(DRAWS, n))


def quality_difference(groups):
    """Paired change in corpus WER, reweighting both edits and words in each draw."""
    errors, words = [], []
    for group in groups:
        a, b = group[0]  # earliest common pass; never score the five replicates as five clips
        if not a["normalized_reference"].strip() or a["normalized_reference"] != b["normalized_reference"]:
            return "Paired WER difference unavailable: missing or mismatched references."
        e, w = corpus([a])
        errors.append(e - corpus([b])[0])
        words.append(w)
    if not words:
        return "Paired WER difference: not run."
    interval = "CI unavailable"
    if len(words) > 1:
        idx = resample(len(words))
        draws = 100 * np.asarray(errors)[idx].sum(axis=1) / np.asarray(words)[idx].sum(axis=1)
        lo, hi = np.quantile(draws, [0.025, 0.975])
        interval = f"95% CI [{lo:+.2f}, {hi:+.2f}]"
    return (f"Corpus WER change (full − faster-whisper): {100 * sum(errors) / sum(words):+.2f} "
            f"percentage points ({interval}; {len(words)} paired clips).")


def paired_reduction(x, y):
    """Ratio of medians, NOT median per-clip reduction. x and y already paired by clip."""
    x, y = np.asarray(x), np.asarray(y)
    value = 1 - np.median(x) / np.median(y)
    if len(x) < 2:
        return value, None
    indices = resample(len(x))
    draws = 1 - np.median(x[indices], axis=1) / np.median(y[indices], axis=1)
    return value, np.quantile(draws, [0.025, 0.975])


def compare(groups, key):
    if not groups:
        return NOT_RUN, NOT_RUN, None
    x = [median(a[key] for a, _ in g) for g in groups]
    y = [median(b[key] for _, b in g) for g in groups]
    reduction, ci = paired_reduction(x, y)
    interval = f"[{ci[0]:+.2%}, {ci[1]:+.2%}]" if ci is not None else "CI unavailable"
    return f"{reduction:+.2%} {interval}", f"{median(y) / median(x):.3f}×", ci


def speed_budget(reference, external, bandwidth, matched):
    """Subtract and model each pass *before* taking its clip's median."""
    def eligible(r):
        return r.get("cached_ms") is not None and r.get("selected_ids") and len(r["selected_ids"]) <= 224

    groups = [[(r, b) for r, b in g if eligible(r)] for g in pairs(reference, external)]
    groups = [g for g in groups if g]
    if not groups:
        return "Not available: need paired reference cached_ms, selection IDs and faster-whisper times."
    if any(r["cached_ms"] > r["latency_ms"] for g in groups for r, _ in g):
        return "Budget withheld: a same-clip warmup event estimate exceeds timed file-to-text latency."
    target = 0.8 * median(median(b["latency_ms"] for _, b in g) for g in groups)
    scenarios = [("Reference as timed", lambda r: r["latency_ms"]),
                 ("Remove non-overlapped cached work", lambda r: r["latency_ms"] - r["cached_ms"])]
    if number(bandwidth) and bandwidth > 0:
        def model(r):
            steps = max(0, len(r["selected_ids"]) - 1)
            reads = sum(1_846_543_360 + 163_840 * p for p in range(4, 4 + steps))
            return r["latency_ms"] - r["cached_ms"] + reads / (bandwidth * 1e6)
        scenarios.append((f"Replace with useful reads at {bandwidth:g} GB/s", model))
    rows = []
    for name, fn in scenarios:
        ms = median(median(fn(r) for r, _ in g) for g in groups)
        rows.append((name, f"{ms:.3f}", f"{ms - target:+.3f}"))
    detail = "" if len(scenarios) == 3 else " Modeled replacement unavailable without measured bandwidth."
    return (f"{len(groups)} clips, {sum(map(len, groups))} paired passes. 0.80 × faster-whisper median = "
            f"{target:.3f} ms ({'matched' if matched else 'diagnostic only'}). "
            f"Scenarios, not measured speedups.{detail}\n\n"
            + table(["Same-wrapper scenario", "Median ms", "ms above target"], rows))


def signature(r):
    return (r["text"], r["normalized_text"], r["normalized_reference"], r.get("tokens"),
            tuple(r["selected_ids"]) if r.get("selected_ids") is not None else None, r.get("stop_reason"))


def mode_metrics(sample, n):
    rows = passes(sample)
    if not rows:
        return [coverage(sample, n), NOT_RUN, NOT_RUN, NOT_RUN, NOT_RUN]
    rtf = median(median(r["latency_ms"] / 1000 / r["duration_s"] for r in reps.values()) for reps in sample.values())
    tokens = [r for r in rows if r.get("tokens") is not None]
    rate = sum(r["tokens"] for r in tokens) * 1000 / sum(r["latency_ms"] for r in tokens) if tokens else None
    peaks = [r["peak_mib"] for r in rows if r.get("peak_mib") is not None]
    cached = [r["cached_ms"] for r in rows if r.get("cached_ms") is not None]
    return [coverage(sample, n), f"{rtf:.4f}", f"{rate:.2f} ({len(tokens)})" if tokens else HIDDEN,
            f"{max(peaks):.1f} ({len(peaks)})" if peaks else HIDDEN,
            f"{median(cached):.3f} ({len(cached)})" if cached else HIDDEN]


def phase_breakdown(path, clips):
    """One instrumented warmup per clip. Sum repeats of each phase, not nested phases."""
    values, seen, failed = defaultdict(list), set(), []
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for i, line in enumerate(lines, 1):
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("error") or row.get("status", "PASS") not in ("PASS", "OK"):
            failed.append(f"{path.name}:{i} {row.get('mode')} {row.get('clip_id')}: {row.get('error', 'failed')}")
            continue
        m, cid = row["mode"], row["clip_id"]
        if m not in WRAPPER or cid not in clips or (m, cid) in seen:
            raise ValueError(f"{path}:{i}: unknown or duplicate warmup")
        seen.add((m, cid))
        totals = defaultdict(lambda: [0, 0])
        for event in row["phases"]:
            stage = event["phase"].partition(":")[0]
            for j, k in enumerate(("host_ms", "stream_ms")):
                if not number(event[k]) or event[k] < 0:
                    raise ValueError(f"{path}:{i}: invalid {k}")
                totals[stage][j] += event[k]
        for stage, times in totals.items():
            values[clips[cid]["split"], m, stage].append(times)
    if not values:
        return None, failed
    rows = [(s, m, literal(stage), len(v), *(f"{median(t):.3f}" for t in zip(*v)))
            for (s, m, stage), v in sorted(values.items())]
    return table(["Split", "Mode", "Warmup phase", "Clips", "Host ms", "Stream ms"], rows), failed


def replay_details(replay):
    for (mode, p), sample in sorted(replay.items()):
        for cid, reps in sorted(sample.items()):
            forced = sum(r["forced"] for r in reps.values())
            yield (literal(cid), mode, p, ",".join(map(str, sorted(reps))), f"{forced}/{len(reps)}",
                   f"{median(r['us'] for r in reps.values()):.2f}")


def detail_rows(audio, clips):
    for (mode, split), sample in sorted(audio.items()):
        for cid, reps in sorted(sample.items()):
            variants = defaultdict(list)
            for i in sorted(reps):
                variants[signature(reps[i])].append(str(i))
            for (text, norm, ref, tokens, ids, stop), indices in variants.items():
                yield (split, literal(cid), mode, ",".join(indices), f"{median(r['latency_ms'] for r in reps.values()):.3f}",
                       tokens if tokens is not None else HIDDEN, len(ids) if ids is not None else HIDDEN,
                       literal(stop or HIDDEN), literal(text), literal(norm), literal(clips[cid]["text"]), literal(ref))


def decision_log_ok(row):
    ids = row.get("selected_ids")
    if not ids or not 2 <= len(ids) <= 224 or 50257 in ids[:-1]:
        return False
    positions = list(range(4, 3 + len(ids)))
    return (row.get("stop_reason") == ("eot" if ids[-1] == 50257 else "length")
            and (ids[-1] == 50257 or len(ids) == 224)
            and row.get("input_ids", ids[:-1]) == ids[:-1]
            and row.get("positions", positions) == positions)


def timing_issues(modes, timing, test, proof, evidence):
    issues = []
    for m in modes:
        rows = passes(timing[m])
        if (evidence.get("validation") or {}).get(m) != "PASS":
            issues.append(f"{m} validation not PASS")
        if m in WRAPPER and not proof[m][1]:
            issues.append(f"{m} launch proof missing or invalid")
        if not test or len(rows) != len(test) * len(REPS):
            issues.append(f"{m} timing incomplete")
        if not all(bound(r, evidence) for r in rows):
            issues.append(f"{m} timing identity mismatch")
        if any(len({signature(r) for r in reps.values()}) > 1 for reps in timing[m].values()):
            issues.append(f"{m} repeat disagreement")
        if m in WRAPPER and not all(decision_log_ok(r) for r in rows):
            issues.append(f"{m} invalid or missing decisions or stops")
        if any(not r["normalized_reference"].strip() for r in rows):
            issues.append(f"{m} empty normalized reference")
    if any(len({r["normalized_reference"] for m in modes for r in timing[m].get(c, {}).values()}) > 1 for c in test):
        issues.append("inconsistent normalized references")
    return issues


def replay_checks(replay, debug, evidence):
    issues, labels = [], {}
    for p in POSITIONS:
        flags = defaultdict(set)
        for m in WRAPPER:
            rows = passes(replay[m, p])
            if not debug or len(rows) != len(debug) * len(REPS) or not all(bound(r, evidence) for r in rows):
                issues.append(f"{m} replay incomplete or unbound")
            for r in rows:
                flags[r["clip_id"]].add(r["forced"])
        if any(len(f) != 1 or (p == 447 and False in f) for f in flags.values()):
            issues.append(f"p={p} inconsistent forced-prefix flags")
        count = sum(True in f for f in flags.values())
        labels[p] = f"p={p}" + (f" ({count}/{len(flags)} synthetic)" if count else "")
    return issues, labels


def fusion_comparison(timing, replay, position_labels, blocked):
    rows, signs = [], []
    for key, label in [*position_labels.items(), (None, "File-to-text")]:
        samples = timing if key is None else {m: replay[m, key] for m in WRAPPER}
        groups = pairs(samples["full"], samples["layerwise"])
        reduction, factor, ci = compare(groups, "latency_ms" if key is None else "us")
        rows.append((label, len(groups), sum(map(len, groups)), reduction, factor))
        signs.append(0 if ci is None or ci[0] <= 0 <= ci[1] else 1 if ci[0] > 0 else -1)
    if blocked:
        interpretation = "Comparison blocked; whether fusion helps outside the decoder remains open."
    elif not signs[-1]:
        interpretation = "The file-to-text difference is inconclusive; a decoder gain need not persist."
    elif signs[-1] > 0:
        interpretation = ("The decoder gain persisted" if all(s > 0 for s in signs[:-1]) else "Full was faster") + " end to end."
    else:
        interpretation = ("The decoder gain reversed" if any(s > 0 for s in signs[:-1]) else "Full was slower") + " end to end."
    return ["## Incremental effect of crossing layer boundaries",
            "Signed reduction = 1 − median(full) / median(layerwise); positive favors full. "
            f"95% paired clip-bootstrap intervals ({DRAWS:,} draws; seed {SEED}). Only common clip/pass pairs enter comparisons.",
            table(["Condition", "Clips", "Pass pairs", "Reduction [95% CI]", "Speedup"], rows),
            interpretation + " This pilot tests one fixed partition, not an optimal fusion strategy."]


def report(results: Path, manifest: Path):
    entries = json_file(manifest).get("clips", [])
    clips = {c["id"]: c for c in entries}
    if len(clips) != len(entries):
        raise ValueError("duplicate manifest clip ID")
    if any(c["split"] not in ("test", "debug", "calibration", "edge") for c in entries):
        raise ValueError("unknown manifest split")
    test = {c for c in clips if clips[c]["split"] == "test"}
    debug = {c for c in clips if clips[c]["split"] == "debug"}
    audio, failed_audio = read_samples(results / "timings.jsonl", clips)
    replay, failed_replay = read_samples(results / "replay.jsonl", clips, replay=True)
    phases, failed_warmups = phase_breakdown(results / "phases.jsonl", clips)
    failed_audio.extend(failed_warmups)
    evidence = json_file(results / "evidence.json")
    traces = {m: json_file(results / f"trace-{m}.json") for m in WRAPPER}
    output = ["# Whisper large-v3 · batch-one latency pilot (target: NVIDIA GeForce RTX 5090)"]
    command = shlex.join(["python", "-m", "bench.report", "--results", str(results), "--manifest", str(manifest)])
    reproduce = (f"## Regenerate from raw evidence\n\n`{command} --out docs/report.md`\n\n"
                 "See [reporting protocol](reporting.md) for the gates and limits.")
    failures = failed_audio + failed_replay
    failures.extend(f"trace-{m}.json: {t['error']}" for m, t in traces.items() if t.get("error"))
    if evidence.get("error"):
        failures.append(f"evidence.json: {evidence['error']}")
    if not (audio or replay or phases or failures or any(traces.values())):
        return "\n\n".join(output + ["Measurements: **not run**. Stretch: **UNVERIFIED**. Three-mode comparison: **NOT RUN**.",
                                      "No measured latencies, launch proof, quality results or bottlenecks to interpret.", reproduce]) + "\n"

    timing = {m: audio[m, "test"] for m in MODES}
    clip_hashes = {clips[c].get("sha256") for c in test | debug} - {None}
    proof = {m: launch_summary(traces[m], m, evidence, clip_hashes) for m in WRAPPER}
    validation = evidence.get("validation") or {}
    device = evidence.get("device", "")
    common = []
    if evidence.get("error"):
        common.append("run error recorded")
    if (device != "NVIDIA GeForce RTX 5090" or evidence.get("visible_gpus", 1) != 1
            or evidence.get("compute_capability") not in ("12.0", [12, 0])):
        common.append("not a verified NVIDIA GeForce RTX 5090")
    if not re.fullmatch("[0-9a-fA-F]{64}", evidence.get("binary_sha256") or "") or not evidence.get("revision"):
        common.append("missing run identity")
    speakers = {str(clips[c]["speaker"]) for c in test if clips[c].get("speaker") not in ("", None)}
    if len(test) < 32 or len(speakers) != len(test):
        common.append("need ≥32 test clips from distinct speakers")
    if len(clip_hashes) != len(test | debug) or not all(re.fullmatch("[0-9a-fA-F]{64}", h) for h in clip_hashes):
        common.append("missing or repeated audio checksums")
    if speakers & {str(clips[c].get("speaker")) for c in clips.keys() - test}:
        common.append("test speaker overlap")
    if failed_audio:
        common.append("failed timing rows")
    if evidence.get("status", "PASS") != "PASS":
        common.append("run marked " + literal(evidence["status"]))

    stretch = common + timing_issues(("full", EXTERNAL), timing, test, proof, evidence)
    if evidence.get("matched") is not True or evidence.get("comparable") is not True:
        stretch.append("matched settings and comparable outputs not attested")
    errors = {m: corpus(list(firsts(timing[m]).values())) for m in MODES}
    if not errors["full"][1] or not errors[EXTERNAL][1]:
        stretch.append("WER denominator missing")
    ms = {m: clip_medians(timing[m], "latency_ms") for m in MODES}
    verdict = "UNVERIFIED"
    if not stretch:
        fast = median(ms["full"]) <= 0.80 * median(ms[EXTERNAL])
        quality = errors["full"][0] <= errors[EXTERNAL][0]
        verdict = "HIT" if fast and quality else "MISSED"

    replay_issues, position_labels = replay_checks(replay, debug, evidence)
    fusion = common + timing_issues(WRAPPER, timing, test, proof, evidence) + replay_issues
    if failed_replay:
        fusion.append("failed replay rows")
    if any(signature(a) != signature(b) for group in pairs(timing["full"], timing["layerwise"]) for a, b in group):
        fusion.append("full and layerwise output mismatch")
    fusion_state = "BLOCKED" if fusion else "COMPLETE"
    output.extend([f"Stretch: **{verdict}**. Three-mode comparison: **{fusion_state}**.",
                   f"Device: {literal(device or 'unknown')}. Revision: {literal(evidence.get('revision', 'unknown'))}. "
                   f"Binary SHA-256: {literal(evidence.get('binary_sha256', 'unknown'))}.",
                   f"Test: {len(test)} clips, {len(speakers)} speakers. Debug replay: {len(debug)} clips. "
                   "Five passes planned per clip and condition. Only test-split audio contributes to performance and WER."])
    for name, issues in (("Stretch", stretch), ("Fusion", fusion)):
        if issues:
            output.append(f"{name} blockers: " + "; ".join(dict.fromkeys(issues)) + ". Treat numbers as diagnostic.")
    if failures:
        output.append("## Failures\n\n" + "\n".join(f"- {literal(f)}" for f in failures))

    rows, extras, counts = [], [], []
    for m in MODES:
        us = [clip_medians(replay[m, p], "us") for p in POSITIONS]
        steps = [f"{median(x):.2f}" if x else NOT_RUN for x in us] if m in WRAPPER else [HIDDEN] * len(POSITIONS)
        e, w = errors[m]
        wer = f"{e / w:.2%} ({e}/{w})" if w else NOT_RUN
        latency = [f"{x:.3f}" for x in np.percentile(ms[m], [50, 95])] if ms[m] else [NOT_RUN] * 2
        rows.append((m, proof[m][0] if m in WRAPPER else HIDDEN, *steps, *latency, wer, literal(validation.get(m, "NOT RUN"))))
        extras.append((m, *mode_metrics(timing[m], len(test))))
        if m in WRAPPER:
            counts.append((m, *(coverage(replay[m, p], len(debug)) for p in POSITIONS)))
    output.extend(["## Warm file-to-text and isolated decoder steps",
                   "Launches show kernels/step (total kernels/steps). Replay columns are µs/step. "
                   "Latency quantiles are over per-clip medians; WER is normalized corpus edits/words, earliest pass per clip.",
                   table(["Mode", "Launches", *position_labels.values(), "Median ms", "p95 ms", "WER", "Validation"], rows),
                   "Coverage is clips observed/planned; passes observed/planned. Parentheses in resource columns count reporting passes. "
                   "Token rate uses total reported tokens / total warm file-to-text seconds on those passes. "
                   "Reference cached ms is the same-clip warmup event estimate reused across repetitions, "
                   "not a timed-pass observation. The speed budget assumes it is non-overlapped.",
                   table(["Mode", "Audio coverage", "Median RTF", "Tokens/s", "Peak MiB", "Median cached ms"], extras),
                   table(["Replay coverage", *position_labels.values()], counts)])
    cold = evidence.get("cold_ms") or {}
    loads = ", ".join(f"{m}: {cold[m]:g}" for m in MODES if number(cold.get(m)))
    output.extend([f"Cold load (ms, excluded): {loads or HIDDEN}. "
                   f"Peak-memory source: {literal(evidence.get('memory_source', 'not recorded'))}.",
                   "Untimed warmup: per-phase totals, median across clips. Stream and host times overlap. "
                   "Cache setup is inside prefill and stop wait inside selection. Package phases are unobservable.",
                   phases or "Warmup phase breakdown: unobservable."])

    output.extend(fusion_comparison(timing, replay, position_labels, fusion))

    def audio_comparison(mode):
        groups = pairs(timing["full"], timing[mode])
        reduction, factor, _ = compare(groups, "latency_ms")
        return f"Full vs {mode}: reduction {reduction}; speedup {factor} ({len(groups)} clips; {sum(map(len, groups))} pass pairs)."

    output.extend([audio_comparison("reference"), "## External package baseline", audio_comparison(EXTERNAL),
                   quality_difference(pairs(timing["full"], timing[EXTERNAL])),
                   "Reduction = 1 − median(full) / median(faster-whisper). Speedup is the inverse latency ratio. "
                   "The stretch target requires ≥20% reduction (1.25×) without higher observed corpus WER. Package timings do not isolate fusion."])
    if not stretch:
        output.append(f"Latency threshold: {'met' if fast else 'missed'}. "
                      f"No observed WER increase: {'yes' if quality else 'no'}.")
    budget_matched = not stretch and not timing_issues(("reference", EXTERNAL), timing, test, proof, evidence)
    calibration = json_file(results / "bandwidth.json")
    bandwidth = evidence.get("bandwidth_gbs")
    if bandwidth is None and calibration.get("device", device) == device:
        bandwidth = calibration.get("bandwidth_gbs")
    output.extend(["## Speed budget", speed_budget(timing["reference"], timing[EXTERNAL], bandwidth, budget_matched),
                   "## Output disagreements"])
    differences = []
    for m in MODES[1:]:
        matches = [g[0] for g in pairs(timing["full"], timing[m])]
        counts = []
        for field in ("text", "normalized_text", "selected_ids", "stop_reason"):
            comparable = [(a[field], b[field]) for a, b in matches if a.get(field) is not None and b.get(field) is not None]
            counts.append(f"{sum(a != b for a, b in comparable)}/{len(comparable)}" if comparable else HIDDEN)
        differences.append((m, *counts))
    output.extend(["Different clips / comparable clips vs full, earliest common pass. Repetition variants are listed separately below.",
                   table(["Other mode", "Raw text", "Normalized", "Selected IDs", "Stop"], differences),
                   "<details><summary>File-to-text medians and transcript variants (IDs = recorded selection count)</summary>",
                   table(["Split", "Clip", "Mode", "Reps", "Clip ms", "Tokens", "IDs", "Stop", "Raw", "Normalized",
                          "Reference", "Norm. reference"], detail_rows(audio, clips)),
                   "</details>", "<details><summary>Per-clip debug replay medians</summary>",
                   table(["Clip", "Mode", "Position", "Reps", "Synthetic passes", "µs/step"], replay_details(replay)),
                   "</details>", "## Bottlenecks and failed ideas",
                   f"Bottlenecks: {literal(evidence.get('bottlenecks', 'not established'))}. "
                   f"Failed ideas: {literal(evidence.get('failed_ideas', 'none recorded'))}. No phase attribution from wall time alone.", reproduce])
    return "\n\n".join(output) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.out and (args.out.resolve() == args.manifest.resolve() or args.out.resolve().suffix in (".json", ".jsonl")):
        parser.error("report must not replace raw evidence")
    try:
        text = report(args.results, args.manifest)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(text.splitlines()[2])
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
