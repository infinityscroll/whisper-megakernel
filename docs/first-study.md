# First study: did fusing across all 32 layers help?

**Yes for the isolated step on the development GPU; not conclusively for whole files.** No desktop GPU result yet. The [retained clean build](selected.md) was the initial development evidence. Its two dev-clean files have 59 normalized reference words. The small sample was for debugging, not the frozen test-clean evaluation.

The NVIDIA RTX PRO 6000 Blackwell Server Edition ran one direct grid-cooperative launch at each cached decision, including the full tied vocabulary projection. On `174-84280-0009`, 12 selections ended at EOT, giving 11 cached steps and 11 launches. The control had 352 launches, exactly 32 per step. The stock same-wrapper path had 14,531. The real reports and token logs are linked by SHA-256. See [why the prefill needed a second instrument](trace.md) and [the raw summary](../results/selected/trace-full.json).

The one-launch and 32-launch outputs matched bitwise in the replay and own-cache tests. Against the manual teacher, maximum singleton raw error was 0.03515625 (limit 0.078125), new KV 0.0078125, hidden 0.01171875 (limit 0.02), minimum hidden cosine 0.9999974. Both debug sequences matched exactly. The [negative optimization](tuning.md) showed why a correct prefix and winner are not enough: changing the accumulation mapping crossed the hidden error budget five steps into a fixed chain.

## Latency interpretation

The [generated paired tables](selected.md) show 6.18–6.86 ms for a full step vs 6.28–6.92 ms for one cooperative kernel per layer. The cross-layer change reduced cached time 0.87–1.61%, including forced positions. File-to-text fell from 278.75 to 277.95 ms, a 0.29% reduction (paired interval −0.23% to +0.48%). A second processing stage, different output lengths or even ordinary noise can obscure such a small effect. Both file passes here produced matching tokens. The [pre-tuning experiment](development.md) showed the same pattern. Two speakers are insufficient to estimate generalization, and no optimal fusion strategy is implied.

The same-wrapper reference took 348.80 ms, full reduced its latency by 20.31% (1.255×); this comparison also changes math implementation and cache handling. The external faster-whisper control was **faster** at 210.09 ms. For scale, the diagnostic full-vs-package reduction is 1 − 277.95/210.09 ≈ **−32.3%** (0.756×), not a 20% win. Package controls ran in a separate rotation, not the three-mode timing block. Both packages and the native modes had 2/59 normalized errors on debug. The 5090 stretch claim requires the complete held-out paired evaluation and is **UNVERIFIED**.

## Why not faster?

The initial [counter profile](../results/development/counters.json) suggests poor latency hiding and phase imbalance, not saturation of nominal DRAM bandwidth. One CTA per SM, very narrow normalization/softmax phases, and 482 grid barriers remain. [The bandwidth model](roofline-selected.md) counts bytes, not waiting. [The fixed trials](trials.md) separately measured smaller CTAs, more V work groups, and aligned reads. No tested change both improved speed and passed all release gates. The objective is a validated mechanism, not a speedup inferred from reducing launch count.

Rebuild and inspect using [the exact staged workflow](reproduction.md). Do not reuse development timing as final evidence. The 5090 differs in SM count, memory and latency despite the common native SM 120 instruction target.

[Retained SASS audit and break-even calculation](assembly.md)
