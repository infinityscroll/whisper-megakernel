"""Offline ordered decoder audit. Input: path to Whisper checkout. Stdlib only."""

from pathlib import Path
from statistics import median
from collections import Counter
from hashlib import sha256
import json, sys, math

POS = (4, 32, 128, 447)
W, D, L = 1280, 64, 32
SOURCE = "ef47bdd8b83bcaca1940e6ad070ef1d023fa9b2f2459c7814d39d83ed00c71ef"
BARRIER = "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
DRAM = "dram__throughput.avg.pct_of_peak_sustained_elapsed"
PHASES = (
    "embed self_norm self_qkv self_score self_softmax self_values self_out "
    "cross_norm cross_query cross_score cross_softmax cross_values cross_out "
    "mlp_norm mlp_up_gelu mlp_down last_norm score_vocab"
).split()


def check(ok, what):
    if not ok:
        raise ValueError(what)


def jobs(total, width, grid):
    """Enumerate job owners in warp_id order, including zero-job CTAs."""
    counts = [0] * grid
    for row in range(total):
        counts[(row // width) % grid] += 1
    return counts


def ownership(plan, p):
    grid, warps = plan["grid"], plan["threads"] // 32
    check(grid > 0 and plan["threads"] % 64 == 0 and warps > 0, "invalid geometry")
    check(plan["value_tile"] == 32 and plan["warp_size"] == 32, "unexpected ordered layout")
    sizes = {
        "self_qkv_rows": 3 * W,
        "self_score_keys": (W // D) * (p + 1),
        "cross_score_tiles": (W // D) * math.ceil(1500 / 8),
        "value_tiles": W // plan["value_tile"],
        "mlp_up_rows": 4 * W,
        "mlp_down_rows": W,
        "vocabulary_rows": 51866,
        "residual_or_cross_q": W,
        "embedding": W,
    }
    widths = {"mlp_down_rows": warps // 2, "value_tiles": 1, "embedding": plan["threads"]}
    return {name: jobs(n, widths.get(name, warps), grid) for name, n in sizes.items()}


def clock_records(rows):
    clips = {r["clip_id"] for r in rows}
    check(len(clips) == 2, "expected both debug clips")
    index = {}
    for r in rows:
        key = (r["p"], r["clip_id"], r["rep"])
        check(key not in index and r["build"] == "clock", "duplicate or mislabeled probe")
        c = r["cycles"]
        check(
            c.keys() == set(PHASES) and all(type(x) == int and x > 0 for x in c.values()), "bad phases"
        )
        index[key] = r
    check(
        index.keys() == {(p, k, i) for p in POS for k in clips for i in range(5)},
        "missing clock sample",
    )
    for p in POS:
        for k in clips:
            check(len({index[p, k, i]["forced"] for i in range(5)}) == 1, "inconsistent continuation")
    return index


def audit(root):
    check(
        sha256((root / "csrc/decoder.cu").read_bytes()).hexdigest() == SOURCE,
        "review source map for changed decoder",
    )
    board = root / "results/live/board-b"

    def load(name):
        return json.loads((board / name).read_text())

    ladder = load("mlp/order-v-even.json")
    counters = load("schedule-controls/counters.json")
    check(ladder["status"] == "PASS" and ladder["control"] == "ordered", "ladder control")
    check(
        counters["role"] == "development"
        and counters["mode"] == "full"
        and counters["preset"] == "ordered",
        "counter scope",
    )
    check(sorted(r["p"] for r in counters["captures"]) == list(POS), "counter positions")
    attrs = {k: b["attributes"] for k, b in ladder["builds"].items()}
    idx = clock_records(ladder["cycles"])
    flags = dict(
        local_norm=True,
        local_self=False,
        fused_probabilities=True,
        split_v=False,
        key_tile=True,
        paired_down=True,
        norm_early=True,
        prefetch=False,
    )
    result = []
    for r in sorted(counters["captures"], key=lambda x: x["p"]):
        p = r["p"]
        a = load(f"schedule-controls/p{p}.json")
        check(
            a["probe"] == p
            and a["status"] == "PASS"
            and all(
                a[k] == counters[k] for k in ("device", "revision", "binary_sha256", "preset", "role")
            ),
            "counter/probe mismatch",
        )
        check(
            (p, r["clip_id"], 0) in idx and idx[p, r["clip_id"], 0]["forced"] == r["forced"],
            "continuation mismatch",
        )
        plan = a["plan"]
        for x, clock in ((plan, False), (attrs["clock"], True), (attrs["ordered"], False)):
            check(
                x["clock_probe"] is clock
                and x["name"] == ladder["device"] == counters["device"]
                and all(x[k] == v for k, v in flags.items())
                and all(x[k] == plan[k] for k in ("grid", "threads", "warp_size", "value_tile")),
                "wrong plan",
            )
        model = a["source_model_not_measurement"]
        check(
            model["grid_sync_calls"]
            == {
                k: 1 + 10 * L - (n - 1)
                for k, n in [("full", 1), ("group8", 4), ("layerwise", L), ("graph32", L)]
            },
            "grid calls",
        )
        work = ownership(plan, p)
        for k, hist in model["jobs_to_ctas_per_invocation"].items():
            check(Counter(work[k]) == {int(n): v for n, v in hist.items()}, "assignment " + k)
        rows = [row for (q, _, _), row in idx.items() if q == p]
        result.append((r, work, rows))
    return ladder, counters, result


def render(root):
    ladder, counter, data = audit(root)
    print("# Ordered Whisper | Board B development, debug cached steps only")
    print(
        "\n"
        + counter["device"]
        + ". Counter/probe revision "
        + counter["revision"]
        + "; separate clock study "
        + ladder["revision"]
        + "."
    )
    print(
        "\nNCU: one full-kernel capture per p, one debug clip. Job counts: source model, not measurements. N = natural, F = forced continuation.\n"
    )
    print(
        "|p|prefix|barrier stall / active warp %|DRAM % peak|self-score jobs|CTAs with self scores / grid|"
    )
    print("|---:|:---:|---:|---:|---:|---:|")
    for r, w, _ in data:
        s = w["self_score_keys"]
        m = r["metrics"]
        print(
            f"|{r['p']}|{'F' if r['forced'] else 'N'}|{m[BARRIER]:.2f}|{m[DRAM]:.2f}|{sum(s)}|{len(s)-s.count(0)}/{len(s)}|"
        )
    print(
        "\nCTA0 thread 0 clock64: median kcycles per step per phase (layer phases summed over 32 layers first); 2 clips × 5 observations pooled. Independent medians do not sum. Not isolated wait durations.\n"
    )
    print(
        "|phase / position|"
        + "".join(f"{r['p']} ({sum(row['forced'] for row in rows)//5}/2 F)|" for r, _, rows in data)
    )
    print("|---|" + "---:|" * len(data))
    for k in PHASES + ["total"]:

        def value(row):
            return sum(row["cycles"].values()) if k == "total" else row["cycles"][k]

        print("|" + k + "|" + "".join(f"{median(map(value,rows))/1000:.2f}|" for _, _, rows in data))
    print(
        "\nStatic assignments unchanged across positions (jobs per CTA : number of CTAs, per invocation):\n"
    )
    for k, s in data[0][1].items():
        if k != "self_score_keys":
            print(
                "- " + k + ": " + ", ".join(f"{n}:{count}" for n, count in sorted(Counter(s).items()))
            )


if __name__ == "__main__":
    render(Path(sys.argv[1]))
