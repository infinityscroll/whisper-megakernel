"""Audit a future three-arm development ladder. No WER or application claim."""

import argparse
import json
import math
import re
from hashlib import sha256
from pathlib import Path
from statistics import median

NAMES = ("ordered", "prob-off", "prob-on")
POSITIONS = (4, 32, 128, 447)
CLIPS = ("174-84280-0009", "1673-143396-0006")
PIN = "0b6c69179710169028335d753f71492a5ada67fc7db7915e746e53ed75379bec"
DEVICE = "NVIDIA RTX PRO 6000 Blackwell Server Edition"


def require(value, why):
    if not value:
        raise ValueError(why)


def audit(r):
    require(
        r["device"] == DEVICE
        and r["status"] == "PASS"
        and not r["cycles"]
        and r["control"] == NAMES[0]
        and set(r["builds"]) == set(NAMES),
        "wrong device, arms or status",
    )
    base = r["builds"]["ordered"]
    require(base["binary_sha256"] == PIN, "not the qualified original")
    require(len({b["binary_sha256"] for b in r["builds"].values()}) == 3, "duplicate binary")
    hardware = {}
    expected = [(cid, p) for cid in CLIPS for p in POSITIONS]
    forced = {}
    for name in NAMES:
        b = r["builds"][name]
        a = b["attributes"]
        require(
            re.fullmatch("[a-f0-9]{64}", b["binary_sha256"])
            and a["name"] == DEVICE
            and a["compute_capability"] == [12, 0]
            and a["binary_version"] == 120
            and a["threads"] == 256
            and a["cooperative"]
            and a["value_tile"] == 32
            and a["fused_probabilities"]
            and a["values8"]
            and not a["split_v"]
            and not a["clock_probe"]
            and a["grid_factor"] == 3
            and a["grid"] == a["sm_count"] * 3 > 0
            and a["active_per_sm"] >= 3
            and a.get("trial_pack_cross_probs")
            is {"ordered": None, "prob-off": False, "prob-on": True}[name],
            "changed plan, mode or insufficient residency",
        )
        for key, value in base["attributes"].items():
            if key not in ("active_per_sm", "registers_per_thread") and not key.startswith("kernel_"):
                require(a[key] == value, "other schedule change: " + key)
        hardware[name] = {
            key: a[key]
            for key in (
                "registers_per_thread",
                "kernel_shared_bytes",
                "kernel_local_bytes",
                "active_per_sm",
                "grid",
            )
        }
        require(
            [(c["clip_id"], c["p"]) for c in b["checks"]] == expected,
            "incomplete or reordered probes",
        )
        for c in b["checks"]:
            key = c["clip_id"], c["p"]
            require(
                c["same_bits"] is True
                and c["failed"] == []
                and c["raw"]["max_abs"] <= 0.078125
                and 0 <= c["hidden_max"] <= 0.02
                and 0 <= c["kv_max"] <= 0.02
                and c["forced"] is forced.setdefault(key, c["forced"]),
                "failed parity gate",
            )
    require(
        [forced[key] for key in expected] == [False, True, True, True, False, False, True, True],
        "changed continuation labels",
    )
    rows = iter(r["timings"])
    output = []
    for cid, p in expected:
        ix = CLIPS.index(cid)
        for trial in range(2):
            samples = {name: [] for name in NAMES}
            for rep in range(5):
                shift = (p + trial + ix + rep) % len(NAMES)
                for order, name in enumerate(NAMES[shift:] + NAMES[:shift]):
                    row = next(rows, None)
                    require(
                        row is not None
                        and row
                        == dict(
                            clip_id=cid,
                            p=p,
                            forced=forced[cid, p],
                            build=name,
                            trial=trial,
                            rep=rep,
                            order=order,
                            us=row["us"],
                        )
                        and math.isfinite(row["us"])
                        and row["us"] > 0,
                        "invalid order or incomplete event sample",
                    )
                    samples[name].append(row["us"])
            us = {k: median(t) for k, t in samples.items()}
            output.append(
                dict(
                    clip_id=cid,
                    p=p,
                    trial=trial,
                    synthetic=forced[cid, p],
                    median_us=us,
                    vs_original=1 - us["prob-on"] / us["ordered"],
                    vs_disabled=1 - us["prob-on"] / us["prob-off"],
                )
            )
    require(next(rows, None) is None, "extra measurements")
    return dict(
        device=DEVICE,
        hardware=hardware,
        timings=output,
        median_reduction={
            k: [median(row[k] for row in output if row["trial"] == i) for i in (0, 1)]
            for k in ("vs_original", "vs_disabled")
        },
        scope="Two public development clips. One restored step. Not continuous decoding or file time.",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ladder", type=Path)
    opts = parser.parse_args()
    raw = opts.ladder.read_bytes()
    print(
        json.dumps(
            dict(raw_sha256=sha256(raw).hexdigest(), **audit(json.loads(raw))),
            indent=2,
            allow_nan=False,
        )
    )
