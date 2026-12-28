"""Exercise receipt guards on synthetic values, never claim these are hardware timings."""

from copy import deepcopy
import pytest
from experiments.ordered import screen as s


def fixture():
    out = dict(device=s.DEVICE, status="PASS", cycles=[], control="ordered", builds={}, timings=[])
    for i, name in enumerate(s.NAMES):
        attrs = dict(
            name=s.DEVICE,
            compute_capability=[12, 0],
            binary_version=120,
            threads=256,
            cooperative=True,
            value_tile=32,
            fused_probabilities=True,
            values8=True,
            split_v=False,
            clock_probe=False,
            grid_factor=3,
            grid=6,
            sm_count=2,
            active_per_sm=3,
            registers_per_thread=7,
            kernel_shared_bytes=8,
            kernel_local_bytes=0,
        )
        if i:
            attrs["trial_pack_cross_probs"] = i == 2
        out["builds"][name] = dict(
            attributes=attrs, binary_sha256=(s.PIN if not i else str(i) * 64), checks=[]
        )
    for j, cid in enumerate(s.CLIPS):
        for p in s.POSITIONS:
            key = dict(clip_id=cid, p=p, forced=p >= 128 or (p == 32 and j == 0))
            for obj in out["builds"].values():
                obj["checks"].append(
                    dict(
                        **key,
                        same_bits=True,
                        failed=[],
                        raw=dict(max_abs=0),
                        hidden_max=0.0,
                        kv_max=0.0,
                    )
                )
            for trial in range(2):
                for rep in range(5):
                    for order in range(3):
                        name = s.NAMES[(j + p + trial + rep + order) % 3]
                        out["timings"].append(
                            dict(**key, trial=trial, rep=rep, build=name, order=order, us=1.0)
                        )
    return out


def test_same_order_and_correctness_required():
    r = fixture()
    assert s.audit(r)["median_reduction"]["vs_original"] == [0, 0]
    for damage in ("position", "identity", "memory", "order", "partial", "bits", "extra"):
        x = deepcopy(r)
        b = x["builds"]["prob-on"]
        if damage == "position":
            b["checks"][-1]["forced"] = False
        if damage == "identity":
            b["attributes"]["trial_pack_cross_probs"] = False
        if damage == "memory":
            b["attributes"]["active_per_sm"] = 2
        if damage == "order":
            x["timings"][4]["order"] = 0
        if damage == "partial":
            x["timings"].pop()
        if damage == "bits":
            b["checks"][0]["same_bits"] = False
        if damage == "extra":
            x["timings"].append(x["timings"][2])
        with pytest.raises(ValueError):
            s.audit(x)
