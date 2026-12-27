import json
import math
import statistics
from pathlib import Path

import numpy as np
import pytest

from wmk import oracle


TOY = json.loads((Path(__file__).parents[1] / "tolerances.json").read_text())["toy"]


def _scalar_step(weights, self_kv, cross_kv, token, p, heads):
    """Independent check: Python floats, compensated sums, no NumPy math."""
    w = {key: value.tolist() for key, value in weights.items()}
    cache, audio = self_kv.tolist(), cross_kv.tolist()
    x = [a + b for a, b in zip(w["token_embedding.weight"][token], w["positional_embedding"][p])]
    dim = len(x) // heads

    def dot(a, b):
        return math.fsum(i * j for i, j in zip(a, b, strict=True))

    def linear(name, values):
        matrix = w[name + ".weight"]
        biases = w.get(name + ".bias", [0.0] * len(matrix))
        return [dot(row, values) + b for row, b in zip(matrix, biases)]

    def norm(name):
        mean = statistics.fmean(x)
        std = math.sqrt(statistics.pvariance(x) + 1e-5)
        return [
            (v - mean) * g / std + b
            for v, g, b in zip(x, w[name + ".weight"], w[name + ".bias"])
        ]

    def attend(q, k, v):
        result = []
        for h in range(heads):
            r = slice(dim * h, dim * (h + 1))
            scores = [dot(q[r], row[r]) / math.sqrt(dim) for row in k]
            peak = max(scores)
            mass = [math.exp(a - peak) for a in scores]
            prob = [a / math.fsum(mass) for a in mass]
            result.extend(dot(prob, col) for col in zip(*(row[r] for row in v)))
        return result

    states = []
    for i, (k, v) in enumerate(cache):
        block = f"blocks.{i}."
        z = norm(block + "attn_ln")
        k[p] = linear(block + "attn.key", z)
        v[p] = linear(block + "attn.value", z)
        ctx = attend(linear(block + "attn.query", z), k[:p + 1], v[:p + 1])
        x = [a + b for a, b in zip(x, linear(block + "attn.out", ctx))]
        q = linear(block + "cross_attn.query", norm(block + "cross_attn_ln"))
        ctx = attend(q, *audio[i])
        x = [a + b for a, b in zip(x, linear(block + "cross_attn.out", ctx))]
        up = linear(block + "mlp.0", norm(block + "mlp_ln"))
        activated = [t * 0.5 * (1 + math.erf(t / math.sqrt(2))) for t in up]
        x = [a + b for a, b in zip(x, linear(block + "mlp.2", activated))]
        states.append(x)
    return linear("token_embedding", norm("ln")), cache, states


def test_seeded_fixture_layout():
    w, s, c, t = oracle.tiny()
    again, s2, c2, t2 = oracle.tiny()
    assert s.shape == (1, 2, 48, 64) and c.shape == (1, 2, 13, 64)
    assert t == t2 and isinstance(t, int) and 0 <= t < 131
    for a, b in ((s, s2), (c, c2)):
        assert a.flags.c_contiguous and a.dtype == np.float16
        np.testing.assert_array_equal(a, b)
    assert len(w) == 25 and "blocks.0.attn.key.bias" not in w
    for key, a in w.items():
        assert not key.startswith("decoder.") and ".cross_attn.key" not in key
        assert ".cross_attn.value" not in key
        assert a.flags.c_contiguous and a.dtype == np.float32
        np.testing.assert_array_equal(a, again[key])
        full = "embedding" in key or "ln." in key
        assert np.array_equal(a, a.astype(np.float16)) != full


@pytest.mark.parametrize("layers", [1, 2])
def test_double_reference_against_compensated_scalar_math(layers):
    args = (*oracle.tiny(layers=layers), 4, 4)
    for actual, expected in zip(oracle.fp64(*args), _scalar_step(*args)):
        assert actual.dtype == np.float64 and actual.flags.c_contiguous
        np.testing.assert_allclose(actual, expected, rtol=0, atol=TOY["fp64_atol"], equal_nan=False)


def test_half_linear_normalization_and_exact_gelu():
    # FP16 accumulation would lose the 1; rounding before the bias would lose a half ulp.
    w = np.array([[2048, 1, -2048], [1, 2**-11, 0], [1 + 2**-13, -1, 0]], np.float32)
    x = np.ones(3, np.float16)
    np.testing.assert_array_equal(oracle._linear(x, w), [1, 1, 0])
    bias = np.array([0.25, 2**-11, 0], np.float32)
    np.testing.assert_array_equal(oracle._linear(x, w, bias), [1.25, 1 + 2**-10, 0])

    # Population variance on a nearly constant row; affine truncation changes this result.
    x = np.array([1 - 2**-10, 1, 1 + 2**-10, 1 + 2**-9], np.float16)
    gain = np.array([1.0004, 1.0004, 0.9999, 0.9997], np.float32)
    bias = np.array([0.01, 0.03, 0.05, 0.07], np.float32)
    z = x.astype(np.float64)
    expected = (z - z.mean()) / math.sqrt(z.var() + 1e-5) * gain + bias
    np.testing.assert_array_equal(oracle._norm(x, gain, bias), expected.astype(np.float16))
    x = np.array([-4, -2.5, -1, 0, 1, 3, 6], np.float16)
    normal = statistics.NormalDist()
    expected = np.array([float(t) * normal.cdf(float(t)) for t in x], np.float16)
    np.testing.assert_array_equal(oracle._gelu(x), expected)


@pytest.mark.parametrize("masked", [True, False])
def test_64_wide_heads_split_scale_rounded_scores_and_probabilities(masked):
    q = np.zeros(128, np.float16)
    kv = np.zeros((2, 3, 128), np.float16)
    q[0] = 6.48828125
    kv[0, :, 0] = [2.8203125, 0.74365234375, -1.9189453125]
    kv[1, :, :3] = np.eye(3)  # Expose each probability.
    kv[1, :, 3] = [1, -1, 0]  # Also distinguish rounding before vs after multiplying by V.
    q[64] = 100
    kv[0, :, 64], kv[1, :, 64] = [0, 100, -100], [1, 4, 7]
    with np.errstate(over="raise", invalid="raise"):
        actual = oracle._attention(q, kv, 2, masked=masked)
    # Only one nonzero product per score: half(half(q*s) * half(k*s)), s = 64**-0.25.
    mass = np.exp([2.2890625, 0.603515625, -1.556640625])
    expected = np.zeros_like(q)
    expected[:3] = mass / mass.sum()
    expected[3] = expected[0] - expected[1]
    expected[64] = 4
    np.testing.assert_array_equal(actual, expected)


def test_step_casts_cache_append_and_tied_projection():
    w, s, c, _ = oracle.tiny(width=4, heads=1, vocab=7, audio=3)
    for array in (*w.values(), s, c):
        array.fill(0)
    w["token_embedding.weight"][0] = [1 + 2**-12, 1, 0, 0]
    w["positional_embedding"][4, 0] = -1  # Would cancel exactly with a half embedding.
    for op in ("attn.out", "cross_attn.out", "mlp.2"):
        w[f"blocks.0.{op}.bias"][1] = 2**-11  # Three half-ulp residuals, separately rounded.
    w["blocks.0.attn_ln.bias"][2] = 2
    w["blocks.0.attn.key.weight"][2, 2] = 1
    w["blocks.0.attn.value.bias"][2] = 5
    w["blocks.0.attn.out.weight"][2, 2] = 1
    c[0, 1, -1, 3] = 3
    w["blocks.0.cross_attn.out.weight"][3, 3] = 1
    w["ln.bias"][:2] = 1
    w["token_embedding.weight"][-1, :2] = [1, 2**-11]
    logits, cache, hidden = oracle.rounded(w, s, c, 0, 4, 1)
    np.testing.assert_array_equal(cache[0, :, 4], [[0, 0, 2, 0], [0, 0, 5, 0]])
    # Uniform attention must include the appended V (5/5) and the final audio V (3/3).
    np.testing.assert_array_equal(hidden, [[2**-12, 1, 1, 1]])
    assert logits[-1] == 1  # Half output, not the FP32 accumulator 1 + 2**-11.


@pytest.mark.parametrize("step", [oracle.fp64, oracle.rounded])
@pytest.mark.parametrize("p", [0, 4, 32, 128, 447])
def test_only_one_row_changes_and_unused_rows_are_invisible(step, p):
    w, s, c, t = oracle.tiny(layers=2, capacity=448, p=p)
    expected, _, states = step(w, s, c, t, p, 4)
    s[:, :, p:] = np.nan  # Includes the slot about to be overwritten.
    before = s.tobytes(), c.tobytes()
    logits, updated, hidden = step(w, s, c, t, p, 4)
    assert before == (s.tobytes(), c.tobytes()) and not np.shares_memory(updated, s)
    assert np.isfinite(updated[:, :, p]).all() and np.isfinite(logits).all()
    reference = s.astype(updated.dtype)
    for rows in (slice(None, p), slice(p + 1, None)):
        assert updated[:, :, rows].tobytes() == reference[:, :, rows].tobytes()
    np.testing.assert_array_equal(logits, expected)
    np.testing.assert_array_equal(hidden, states)


@pytest.mark.parametrize(
    "layers,heads,audio,vocab,capacity,p",
    [(32, 4, 13, 131, 48, 4), (1, 1, 1500, 51866, 448, 447)],
    ids=["32-blocks", "full-vocabulary-last-position"],
)
def test_stack_and_tied_tail(layers, heads, audio, vocab, capacity, p):
    w, s, c, _ = oracle.tiny(layers, 64, heads, audio, vocab, capacity, p)
    logits, cache, states = oracle.rounded(w, s, c, vocab - 1, p, heads)
    assert logits.shape == (vocab,) and logits.dtype == np.float32
    assert cache.shape == s.shape and states.shape == (layers, 64)
    assert cache.dtype == states.dtype == np.float16
    for array in (logits, cache, states):
        assert array.flags.c_contiguous and np.isfinite(array).all()
    np.testing.assert_array_equal(logits, logits.astype(np.float16))
    # Recompute the final, non-tile-aligned row directly with a high-precision dot.
    z = oracle._norm(states[-1], w["ln.weight"], w["ln.bias"])
    row = w["token_embedding.weight"][-1].astype(np.float16)
    tail = math.fsum(float(a) * float(b) for a, b in zip(z, row))
    assert logits[-1] == np.float16(tail)


def test_fixed_32_step_chain_preserves_independent_cache_histories():
    w, half, c, token = oracle.tiny(layers=2)
    double = half.copy()
    for offset in range(32):
        p = 4 + offset
        forced = (token + 17 * offset) % 131
        a, half, h = oracle.rounded(w, half, c, forced, p, 4)
        b, double, z = oracle.fp64(w, double, c, forced, p, 4)
        # Seeded smoke bounds only; not a generic FP16-vs-FP64 accuracy guarantee.
        for x, y, key in ((a, b, "logits"), (half[:, :, p], double[:, :, p], "kv"), (h, z, "hidden")):
            np.testing.assert_allclose(
                x, y, rtol=0, atol=TOY[key + "_max_abs"], equal_nan=False,
                err_msg=f"{key} at position {p}",
            )
    assert not np.array_equal(half[:, :, 4:36], double[:, :, 4:36])


@pytest.mark.parametrize("args", [{"audio": 0}, {"heads": 3}, {"capacity": 449}, {"seed": None}])
def test_invalid_fixture_parameters(args):
    with pytest.raises(ValueError):
        oracle.tiny(**args)


@pytest.mark.parametrize("step", [oracle.fp64, oracle.rounded])
def test_invalid_step_inputs(step):
    w, s, c, t = oracle.tiny(capacity=448)
    for token, p, heads in ((t, -1, 4), (t, 448, 4), (t, 4.0, 4), (-1, 4, 4), (131, 4, 4), (t, 4, 3)):
        with pytest.raises(ValueError):
            step(w, s, c, token, p, heads)
    with pytest.raises(ValueError):
        step(w, s, c[:, :1], t, 4, 4)
    with pytest.raises(ValueError):
        step(w, s.astype(np.float32), c, t, 4, 4)
    w["blocks.0.attn.key.bias"] = np.zeros(64, np.float32)
    with pytest.raises(ValueError, match="key.bias"):
        step(w, s, c, t, 4, 4)
