"""Offline model only. Run from whisper-megakernel with python3 -BS."""

import hashlib, json, statistics, struct
from pathlib import Path

assert __debug__
assert (
    hashlib.sha256(Path("csrc/decoder.cu").read_bytes()).hexdigest()
    == "ef47bdd8b83bcaca1940e6ad070ef1d023fa9b2f2459c7814d39d83ed00c71ef"
)
x = json.loads(Path("results/live/board-b/mlp/order-v-even.json").read_text())
for b in ["ordered", "clock"]:
    a = x["builds"][b]["attributes"]
    assert (
        a["threads"],
        a["value_tile"],
        a["values8"],
        a["fused_probabilities"],
        a["split_v"],
        a["striped_input"],
    ) == (256, 32, True, True, False, False)
    assert a["grid"] == a["sm_count"] * a["grid_factor"] <= a["sm_count"] * a["active_per_sm"]
    print(b, "grid, active/SM, registers:", a["grid"], a["active_per_sm"], a["registers_per_thread"])
for p in [4, 32, 128, 447]:
    r = [z["cycles"] for z in x["cycles"] if z["p"] == p and z["build"] == "clock"]
    med = statistics.median
    print(
        "p",
        p,
        "n",
        len(r),
        "cross_values cycles median",
        med(z["cross_values"] for z in r),
        "median share %.2f%%" % med(100 * z["cross_values"] / sum(z.values()) for z in r),
        "top phase",
        max(r[0], key=lambda k: med(z[k] for z in r)),
    )
W, N = 1280, 1500


# Every positive grid: 1..39 cover repeated tiles, >=40 equivalent modulo idle CTAs.
def owners(grid, repeat=True):
    seen = []
    for b in range(grid):
        for tile in range(b, 40, grid if repeat else 40):
            for lane in range(32):
                col = 32 * tile + lane
                assert col // 64 == tile // 2
                seen.append(col)
    assert sorted(seen) == list(range(W))


for grid in [*range(1, 41), 564]:
    owners(grid)
print("PASS owners: grids 1..40, 564; larger grids add idle CTAs only")


def scatter(t):
    return (t & ~63) + 8 * (t & 7) + ((t >> 3) & 7) if t < 1472 else t


def route(dst=scatter, flip=0, end=N):
    # Track symbolic output of h(expf(...)*inv); order never depends on its value.
    shared = [None] * N
    for tid in range(256):
        for t in range(tid, N, 256):
            i = dst(t)
            assert 0 <= i < N and shared[i] is None
            shared[i] = t
    chains = []
    for g in range(8):
        trace = []
        for chunk in range(23):
            start = 64 * chunk + 8 * g
            assert start % 8 == 0 and start + 7 < 1472
            for j in range(4):
                for hi in [0, 1]:
                    u = 2 * j + hi
                    trace.append((shared[start + (u ^ flip)], (8 * chunk + g) * 8 + u))
        trace.extend((shared[t], t) for t in range(1472 + g, end, 8))
        assert [t for t, _ in trace] == list(range(g, N, 8))
        chains.append(trace)
    return chains


chains = route()
# Independent reference: invert the packed V layout for all 1,920,000 offsets.
seen = bytearray(W * N)
for col in range(W):
    for g, trace in enumerate(chains):
        for t, i in trace:
            if t < 1472:
                off = ((i // 8) * W + col) * 8 + i % 8
                ref = ((t // 64 * 8 + t % 8) * W + col) * 8 + t // 8 % 8
            else:
                off, ref = i * W + col, t * W + col
            assert off == ref and not seen[off]
            seen[off] = 1
assert all(seen)
print("PASS V: all offsets and ordered FMA operands;", list(map(len, chains)), "per column")
for bits in range(65536):
    # Bit transport only, including -0 and all NaNs. No FP conversions here.
    word = int.from_bytes(struct.pack("<HH", bits, bits ^ 65535), "little")
    assert word & 65535 == bits and word >> 16 == bits ^ 65535
print("PASS: every half bit pattern in each pair position")
print("probability read expressions per layer (warp count):", 40 * 1500, "->", 40 * (23 * 8 + 28))


def reject(name, fn):
    try:
        fn()
    except AssertionError:
        print("rejected", name)
        return
    raise AssertionError("survived " + name)


reject("natural write with packed read", lambda: route(lambda t: t))
reject("transpose incomplete tail", lambda: route(lambda t: (t & ~63) + 8 * (t & 7) + ((t >> 3) & 7)))
reject("reverse packed halves", lambda: route(flip=1))
reject("drop last position", lambda: route(end=1499))
reject("no grid stride", lambda: owners(39, False))


def rnd(x, fmt="f"):
    return struct.unpack("<" + fmt, struct.pack("<" + fmt, x))[0]


# Dyadic witnesses: identical exact products, FP32 additions before final half.
large = 0.25 * 32768
tiny = 2**-11 * 0.5
baseline = rnd(rnd(rnd(large + tiny) - large), "e")
reordered = rnd(rnd(rnd(large - large) + tiny), "e")
assert baseline == 0 and reordered == tiny
# Tie immediately above 1/2. Subtract 1/2 after multiplying by one.
p = 0.5 + 2**-12
assert rnd(rnd(p, "e") - 0.5, "e") == 0 and rnd(p - 0.5, "e") == 2**-12
print("reorder / delayed half-cast counterexamples: 0 vs", tiny, "in both cases")
