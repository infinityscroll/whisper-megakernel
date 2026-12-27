# CPU cached-step oracles

`wmk.oracle` checks the math of one **unfiltered** decoder step, without PyTorch, CUDA, audio or a checkpoint. The fixture is synthetic. Neither oracle substitutes for a replay of the loaded large-v3 model.

```sh
PYTHONPATH=python:. .venv/bin/python -m pytest tests/cpu/test_oracle.py
```

```python
from wmk.oracle import tiny, rounded, fp64

w, cache, audio, token = tiny(layers=2, p=4)
logits, half_cache, hidden = rounded(w, cache, audio, token, p=4, heads=4)
logits64, double_cache, hidden64 = fp64(w, cache, audio, token, p=4, heads=4)
```

## Fixture and outputs

`tiny(layers=1, width=64, heads=4, audio=13, vocab=131, capacity=48, p=4, seed=37)` uses a local NumPy generator. The token is a Python integer in `[0, vocab)`, not a selection from a tokenizer. Arrays are C-contiguous.

- `w` uses `model.decoder.state_dict()` names with no `decoder.` prefix. Cross K/V projections are omitted because their outputs are inputs. All weights are FP32. Linear weights and biases have half-representable values; token and position embeddings and LayerNorm affine parameters retain full FP32 draws.
- `cache` and `audio` are FP16, shaped `[layers, 2, capacity, width]` and `[layers, 2, audio, width]`. Index 0 is K and 1 is V. Only self rows before `p` are valid on entry. Later slots contain distinct finite guards, not padding. The toy permits `0 <= p < capacity <= 448` to exercise an empty prefix; real cached decoding starts at 4.
- Both functions return raw logits `[vocab]`, a **copy** of the self cache with row `p` replaced in each layer, and `[layers, width]` states **after** each block's last residual, before the final norm. Compare `updated[:, :, p, :]` and `hidden[i]` to localize a mismatch. Inputs, including cross K/V, stay untouched.
- `rounded` returns FP32, FP16, FP16 respectively. `fp64` returns three FP64 arrays and accepts its own FP64 cache on the next step. For a chain, give each path its own returned cache, the same forced token and the incremented position. For a single-step comparison, start from the same inputs.

## Arithmetic and checks

The contract follows OpenAI's pinned [decoder and manual attention](https://github.com/openai/whisper/blob/31243bad24cc746f07d4c8bfdd2d974872cb1803/whisper/model.py#L39-L249). The two implementations share input validation, not their math.

`fp64` widens the stored inputs before doing math, uses a separate loop over heads with a single `1/sqrt(head_dim)` score scale and evaluates GELU via the complementary error function. A third implementation in the tests uses Python scalar arithmetic, `math.fsum`, population variance and `erf` to cross-check one and two blocks at `toy.fp64_atol` from [the gate file](../tests/tolerances.json).

`rounded` adds token and position in FP32 **before** converting to half. It computes LayerNorm with FP32 affine parameters and population variance plus `1e-5`, and uses the erf form of GELU, not the tanh approximation. Each projection consumes half operands, accumulates in FP32, adds any half bias before rounding, and returns half. Each residual addition rounds separately. The tied vocabulary dot rounds to half before widening to FP32.

Self attention writes **unscaled** K/V, then includes the new row. Q and K are scaled separately by `head_dim**-0.25` and rounded to half. Scores round to half before the self mask promotes them: a single query takes `mask[:1, :1]`, a broadcast FP32 zero, so all valid keys remain visible. Cross scores widen directly. Max-subtracted softmax runs in FP32; probabilities round to half before the product with V.

The tests isolate the casts with constructed inputs, poison unused cache slots, check untouched bytes and reject position 448. They also exercise 32 blocks at toy width, two 64-wide heads, and a separate last-position case with 1,500 audio rows and all 51,866 vocabulary rows. The two-block, 32-step chain uses the toy absolute bounds as a seeded sanity check, **not** a universal bound on half-versus-double error. NumPy's reductions and host math functions need not match a CUDA reduction tree or device math bit for bit. GPU checks must compare half outputs against `rounded` and use independent real-model gates for production.
