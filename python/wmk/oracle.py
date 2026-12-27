"""CPU oracles for one unfiltered cached decoder step. No checkpoint or audio required."""

import math

import numpy as np


def _shapes(layers, width, vocab, capacity):
    shapes = {
        "positional_embedding": (capacity, width),
        "token_embedding.weight": (vocab, width),
    }

    def affine(name, out, inputs=None, *, bias=True):
        shapes[name + ".weight"] = (out,) if inputs is None else (out, inputs)
        if bias:
            shapes[name + ".bias"] = (out,)

    for layer in range(layers):
        block = f"blocks.{layer}."
        for attn in ("attn", "cross_attn"):
            prefix = block + attn
            affine(prefix + ".query", width, width)
            if attn == "attn":  # Cross K/V have already been projected.
                affine(prefix + ".key", width, width, bias=False)
                affine(prefix + ".value", width, width)
            affine(prefix + ".out", width, width)
            affine(prefix + "_ln", width)
        affine(block + "mlp.0", 4 * width, width)
        affine(block + "mlp.2", width, 4 * width)
        affine(block + "mlp_ln", width)
    affine("ln", width)
    return shapes


def _integer(x):
    return isinstance(x, (int, np.integer)) and not isinstance(x, bool)


def _geometry(layers, width, heads, audio, vocab, capacity, p):
    dims = layers, width, heads, audio, vocab, capacity
    if not all(_integer(n) and n > 0 for n in dims) or width % heads:
        raise ValueError("positive dimensions and a width divisible by heads required")
    if not _integer(p) or not 0 <= p < capacity <= 448:
        raise ValueError("expected 0 <= p < capacity <= 448")


def tiny(layers=1, width=64, heads=4, audio=13, vocab=131, capacity=48, p=4, seed=37):
    """Return synthetic (decoder state dict, self KV, cross KV, token) for position p."""
    _geometry(layers, width, heads, audio, vocab, capacity, p)
    if not _integer(seed) or seed < 0:
        raise ValueError("seed must be a nonnegative integer")
    rng = np.random.default_rng(seed)

    def draw(shape, std):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(std)

    weights = {}
    for name, shape in _shapes(layers, width, vocab, capacity).items():
        if name == "token_embedding.weight":
            value = draw(shape, 1 / math.sqrt(width))
        elif name == "positional_embedding":
            value = draw(shape, 0.08)
        elif name.startswith("ln.") or "_ln." in name:
            value = draw(shape, 0.03) + np.float32(name.endswith("weight"))
        else:
            std = 0.65 / math.sqrt(shape[1]) if len(shape) == 2 else 0.02
            value = draw(shape, std).astype(np.float16).astype(np.float32)
        weights[name] = value

    self_kv = draw((layers, 2, capacity, width), 0.65)
    self_kv[:, :, p:] += 4  # Distinct finite guards; no zero padding to attend to.
    cross_kv = draw((layers, 2, audio, width), 0.65)
    return weights, self_kv.astype(np.float16), cross_kv.astype(np.float16), int(rng.integers(vocab))


def _check(weights, self_kv, cross_kv, token, p, heads, dtypes):
    if self_kv.ndim != 4 or cross_kv.ndim != 4:
        raise ValueError("expected [layers, 2, sequence, width] caches")
    layers, pair, capacity, width = self_kv.shape
    audio = cross_kv.shape[2]
    if pair != 2 or cross_kv.shape != (layers, 2, audio, width):
        raise ValueError("inconsistent cache shapes")
    if self_kv.dtype not in dtypes or cross_kv.dtype not in dtypes:
        raise ValueError("incorrect cache dtype")
    table = weights.get("token_embedding.weight")
    if table is None or table.ndim != 2:
        raise ValueError("missing or malformed token_embedding.weight")
    vocab = len(table)
    _geometry(layers, width, heads, audio, vocab, capacity, p)
    if not _integer(token) or not 0 <= token < vocab:
        raise ValueError("token outside vocabulary")
    expected = _shapes(layers, width, vocab, capacity)
    if weights.keys() != expected.keys():
        raise ValueError(f"unexpected or missing weights: {weights.keys() ^ expected.keys()}")
    for name, shape in expected.items():
        if weights[name].shape != shape or weights[name].dtype != np.float32:
            raise ValueError(f"expected float32 {shape} for {name}")
    return layers, width


def fp64(weights, self_kv, cross_kv, token, p, heads):
    """Real-valued decoder math in double precision, including state carried to the next step."""
    layers, width = _check(weights, self_kv, cross_kv, token, p, heads, (np.float16, np.float64))
    cache = self_kv.astype(np.float64, order="C")
    hidden = np.empty((layers, width), dtype=np.float64)
    dim = width // heads

    def project(name, x):
        y = np.einsum("ij,j->i", weights[name + ".weight"], x, dtype=np.float64)
        return y + weights.get(name + ".bias", 0)

    def normalize(name, x):
        z = (x - x.mean()) / math.sqrt(x.var() + 1e-5)
        return z * weights[name + ".weight"] + weights[name + ".bias"]

    def attend(q, k, v):
        out = np.empty_like(q)
        for start in range(0, width, dim):
            head = slice(start, start + dim)
            dots = np.einsum("ij,j->i", k[:, head], q[head], dtype=np.float64)
            scores = dots / math.sqrt(dim)
            mass = np.exp(scores - scores.max())
            total = np.einsum("i,ij->j", mass, v[:, head], dtype=np.float64)
            out[head] = total / mass.sum()
        return out

    x = np.add(
        weights["token_embedding.weight"][token], weights["positional_embedding"][p], dtype=np.float64
    )
    for i in range(layers):
        block = f"blocks.{i}."
        for kind in ("attn", "cross_attn"):
            name = block + kind
            z = normalize(name + "_ln", x)
            if kind == "attn":
                cache[i, 0, p] = project(name + ".key", z)
                cache[i, 1, p] = project(name + ".value", z)
                kv = cache[i, :, :p + 1]
            else:
                kv = cross_kv[i]
            context = attend(project(name + ".query", z), *kv)
            x += project(name + ".out", context)
        h = project(block + "mlp.0", normalize(block + "mlp_ln", x))
        cdf = np.fromiter((0.5 * math.erfc(-t / math.sqrt(2)) for t in h), dtype=np.float64)
        x += project(block + "mlp.2", h * cdf)
        hidden[i] = x
    return project("token_embedding", normalize("ln", x)), cache, hidden


def _linear(x, weight, bias=None):
    # Products of two half inputs are exact in FP32. Add bias before rounding the sum.
    acc = np.multiply(weight.astype(np.float16), x, dtype=np.float32).sum(axis=1)
    if bias is not None:
        acc += bias.astype(np.float16)
    return acc.astype(np.float16)


def _norm(x, gain, bias):
    z = x.astype(np.float32)
    z -= z.mean()
    inv_std = np.float32(1) / np.sqrt((z * z).mean() + np.float32(1e-5))
    return (z * inv_std * gain + bias).astype(np.float16)


def _gelu(x):
    z = x.astype(np.float32)
    arg = z * np.float32(math.sqrt(0.5))
    erf = np.fromiter(map(math.erf, arg), dtype=np.float32, count=z.size)
    cdf = np.float32(0.5) * (np.float32(1) + erf)
    return (z * cdf).astype(np.float16)


def _attention(q, kv, heads, *, masked):
    dim = q.size // heads
    k, v = kv.reshape(2, -1, heads, dim)
    scale = np.float32(dim ** -0.25)
    q = (q.reshape(heads, dim).astype(np.float32) * scale).astype(np.float16)
    k = (k.astype(np.float32) * scale).astype(np.float16)
    scores = np.multiply(k, q, dtype=np.float32).sum(axis=2).astype(np.float16)
    if masked:
        # One query: mask[:1, :1] is a broadcast FP32 zero, not a p-by-p triangle.
        scores = scores + np.zeros((1, 1), dtype=np.float32)
    scores = scores.astype(np.float32, copy=False)
    mass = np.exp(scores - scores.max(axis=0))
    prob = (mass / mass.sum(axis=0)).astype(np.float16)
    context = np.multiply(v, prob[..., None], dtype=np.float32).sum(axis=0)
    return context.astype(np.float16).reshape(-1)


def rounded(weights, self_kv, cross_kv, token, p, heads):
    """Manual FP16 path: return FP32 raw logits, a new FP16 cache, and FP16 block outputs."""
    layers, width = _check(weights, self_kv, cross_kv, token, p, heads, (np.float16,))
    cache = self_kv.copy()
    hidden = np.empty((layers, width), dtype=np.float16)

    def linear(x, name):
        return _linear(x, weights[name + ".weight"], weights.get(name + ".bias"))

    def norm(x, name):
        return _norm(x, weights[name + ".weight"], weights[name + ".bias"])

    table = weights["token_embedding.weight"]
    x = (table[token] + weights["positional_embedding"][p]).astype(np.float16)
    for i in range(layers):
        block = f"blocks.{i}."
        z = norm(x, block + "attn_ln")
        q = linear(z, block + "attn.query")
        cache[i, 0, p] = linear(z, block + "attn.key")
        cache[i, 1, p] = linear(z, block + "attn.value")
        context = _attention(q, cache[i, :, :p + 1], heads, masked=True)
        x = np.add(x, linear(context, block + "attn.out"), dtype=np.float16)

        q = linear(norm(x, block + "cross_attn_ln"), block + "cross_attn.query")
        context = _attention(q, cross_kv[i], heads, masked=False)
        x = np.add(x, linear(context, block + "cross_attn.out"), dtype=np.float16)

        h = linear(norm(x, block + "mlp_ln"), block + "mlp.0")
        x = np.add(x, linear(_gelu(h), block + "mlp.2"), dtype=np.float16)
        hidden[i] = x
    logits = _linear(norm(x, "ln"), table).astype(np.float32)
    return logits, cache, hidden
