# Ordered schedule trials on NVIDIA RTX PRO 6000 Blackwell

Two dev-clean clips, two paired rounds of five timed events per build and position, after two warmups. Cells are medians of two clip medians. Time covers a whole cached `full` step, no restoration; p=32 is forced on one clip, p=128 and 447 on both. Reduction columns are the median and minimum of four signed position reductions vs the indicated control. Every candidate in a table matched the original raw logit, hidden and updated KV bits on all eight singleton states and matched its own layerwise control. The independent 32-speaker set is **not** used here.

Each block of trials has a separate revision. Parent comparisons are **within** a block. Capacity means the maximum reported by the occupancy API, not the requested number of CTAs per SM. Clock runs have their own binary hashes, are excluded from all timing tables, and can perturb the instruction schedule. The final evidence requires fresh noninstrumented runs.

## Normalization, loop unrolling and first packing attempt

`0a1c98e529` · [raw results](../results/optimization/screen.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6240.7 | 6254.1 | 6388.0 | 6907.7 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6231.8 | 6253.8 | 6389.2 | 6909.4 | +0.00% | +0.00% |
| local | portable | 1 | 69 | 3 | 9043.1 | 9078.3 | 9285.0 | 10020.6 | -45.11% | -45.35% |
| local | portable | 2 | 69 | 3 | 9037.9 | 9081.8 | 9282.1 | 10019.7 | -45.12% | -45.28% |
| unroll | portable | 1 | 72 | 3 | 9395.2 | 9440.1 | 9639.9 | 10384.6 | -50.73% | -50.94% |
| unroll | portable | 2 | 72 | 3 | 9398.5 | 9438.4 | 9635.9 | 10384.2 | -50.81% | -50.92% |
| striped | unroll | 1 | 70 | 3 | 8712.0 | 8757.3 | 8962.0 | 9726.3 | +7.13% | +6.34% |
| striped | unroll | 2 | 70 | 3 | 8709.5 | 8758.7 | 8963.1 | 9729.9 | +7.09% | +6.30% |
| values | portable | 1 | 64 | 4 | 6345.2 | 6369.2 | 6501.3 | 7018.3 | -1.72% | -1.84% |
| values | portable | 2 | 64 | 4 | 6346.6 | 6365.1 | 6499.1 | 7017.3 | -1.75% | -1.84% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| clock | cross_values | 21.55 | 21.50 | 21.05 | 19.48 |
| clock | cross_score | 20.78 | 20.74 | 20.30 | 18.79 |
| clock | self_qkv | 11.94 | 11.90 | 11.67 | 10.80 |
| clock | mlp_down | 10.42 | 10.40 | 10.18 | 9.43 |
| clock | mlp_up_gelu | 9.70 | 9.66 | 9.48 | 8.76 |
| clock | self_out | 3.29 | 3.27 | 3.18 | 2.93 |
| clock | cross_out | 3.31 | 3.26 | 3.18 | 2.94 |
| clock | cross_query | 3.20 | 3.22 | 3.17 | 2.93 |
| clock | cross_norm | 3.01 | 2.99 | 2.94 | 2.71 |
| clock | mlp_norm | 3.00 | 2.98 | 2.92 | 2.71 |
| clock | self_norm | 2.39 | 2.39 | 2.34 | 2.17 |
| clock | cross_softmax | 1.80 | 1.78 | 1.75 | 1.61 |
| clock | self_score | 1.69 | 1.73 | 2.53 | 5.99 |
| clock | score_vocab | 1.47 | 1.46 | 1.43 | 1.33 |
| clock | self_softmax | 1.27 | 1.31 | 1.28 | 1.36 |
| clock | self_values | 1.07 | 1.28 | 2.50 | 5.97 |
| clock | last_norm | 0.08 | 0.08 | 0.07 | 0.07 |
| clock | embed | 0.03 | 0.03 | 0.03 | 0.03 |

## Short unroll, shared queries and cache hints

`e4dc489dd2` · [raw results](../results/optimization/cache.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6234.4 | 6257.2 | 6389.7 | 6908.1 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6229.3 | 6259.7 | 6389.4 | 6908.1 | +0.00% | +0.00% |
| keys | portable | 1 | 72 | 3 | 5847.1 | 5871.8 | 6002.0 | 6519.8 | +6.11% | +5.62% |
| keys | portable | 2 | 72 | 3 | 5844.9 | 5869.5 | 6003.2 | 6518.9 | +6.11% | +5.63% |
| packed | portable | 1 | 72 | 3 | 6032.2 | 6055.7 | 6191.3 | 6705.5 | +3.16% | +2.93% |
| packed | portable | 2 | 72 | 3 | 6029.9 | 6057.2 | 6190.9 | 6700.6 | +3.15% | +3.00% |
| bypass | packed | 1 | 64 | 4 | 6147.7 | 6169.3 | 6303.2 | 6819.6 | -1.84% | -1.92% |
| bypass | packed | 2 | 64 | 4 | 6143.2 | 6167.8 | 6305.1 | 6815.8 | -1.83% | -1.88% |
| hints | portable | 1 | 68 | 3 | 7237.5 | 7264.0 | 7448.1 | 8085.0 | -16.33% | -17.04% |
| hints | portable | 2 | 68 | 3 | 7240.2 | 7261.5 | 7448.0 | 8080.9 | -16.40% | -16.98% |

## Lossless V packets and residency

`aee8c688db` · [raw results](../results/optimization/temporal.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6230.6 | 6252.3 | 6390.8 | 6908.3 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6231.9 | 6256.2 | 6392.8 | 6905.1 | +0.00% | +0.00% |
| keys | portable | 1 | 72 | 3 | 5851.0 | 5868.3 | 6006.7 | 6525.4 | +6.05% | +5.54% |
| keys | portable | 2 | 72 | 3 | 5848.4 | 5868.6 | 6004.7 | 6522.7 | +6.11% | +5.54% |
| dual | keys | 1 | 72 | 3 | 5639.3 | 5658.7 | 5796.1 | 6311.9 | +3.54% | +3.27% |
| dual | keys | 2 | 72 | 3 | 5640.7 | 5655.0 | 5797.5 | 6310.7 | +3.50% | +3.25% |
| value8 | dual | 1 | 71 | 3 | 5069.1 | 5087.7 | 5179.5 | 5578.1 | +10.37% | +10.09% |
| value8 | dual | 2 | 71 | 3 | 5068.5 | 5086.2 | 5175.2 | 5575.0 | +10.44% | +10.06% |
| double | portable | 1 | 72 | 3 | 5495.2 | 5515.4 | 5597.8 | 5999.9 | +12.11% | +11.79% |
| double | portable | 2 | 72 | 3 | 5494.0 | 5514.1 | 5597.0 | 5996.9 | +12.15% | +11.84% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| dualclock | cross_values | 22.49 | 22.40 | 21.89 | 20.05 |
| dualclock | cross_score | 16.57 | 16.52 | 16.12 | 14.78 |
| dualclock | mlp_down | 12.04 | 12.00 | 11.71 | 10.74 |
| dualclock | mlp_up_gelu | 10.98 | 10.96 | 10.68 | 9.79 |
| dualclock | self_qkv | 8.87 | 8.85 | 8.62 | 7.90 |
| dualclock | cross_out | 3.75 | 3.74 | 3.64 | 3.35 |
| dualclock | self_out | 3.71 | 3.73 | 3.65 | 3.33 |
| dualclock | cross_query | 3.70 | 3.69 | 3.60 | 3.32 |
| dualclock | mlp_norm | 3.40 | 3.37 | 3.31 | 3.02 |
| dualclock | cross_norm | 3.39 | 3.36 | 3.30 | 3.02 |
| dualclock | self_norm | 2.72 | 2.70 | 2.65 | 2.42 |
| dualclock | cross_softmax | 2.03 | 2.01 | 1.98 | 1.80 |
| dualclock | self_score | 1.90 | 1.96 | 2.82 | 6.68 |
| dualclock | score_vocab | 1.67 | 1.67 | 1.64 | 1.49 |
| dualclock | self_softmax | 1.44 | 1.48 | 1.44 | 1.51 |
| dualclock | self_values | 1.22 | 1.45 | 2.84 | 6.67 |
| dualclock | last_norm | 0.08 | 0.08 | 0.08 | 0.07 |
| dualclock | embed | 0.03 | 0.03 | 0.03 | 0.03 |

## Combine packet layout and grid occupancy

`479f93969c` · [raw results](../results/optimization/residency.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6235.8 | 6256.0 | 6388.5 | 6909.5 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6234.4 | 6258.4 | 6389.4 | 6906.4 | +0.00% | +0.00% |
| value8 | portable | 1 | 71 | 3 | 5070.4 | 5088.8 | 5178.4 | 5581.0 | +18.82% | +18.66% |
| value8 | portable | 2 | 71 | 3 | 5068.9 | 5089.1 | 5176.8 | 5580.6 | +18.84% | +18.68% |
| resident | value8 | 1 | 71 | 3 | 4796.4 | 4824.4 | 4866.6 | 5183.4 | +5.71% | +5.19% |
| resident | value8 | 2 | 71 | 3 | 4796.1 | 4826.4 | 4865.0 | 5183.2 | +5.70% | +5.16% |
| packet | resident | 1 | 64 | 4 | 4730.4 | 4757.0 | 4839.9 | 5241.0 | +0.96% | -1.11% |
| packet | resident | 2 | 64 | 4 | 4729.3 | 4754.8 | 4841.4 | 5239.9 | +0.94% | -1.09% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| packetclock | cross_values | 16.47 | 16.35 | 16.08 | 14.78 |
| packetclock | mlp_down | 15.65 | 15.58 | 15.29 | 14.13 |
| packetclock | cross_score | 10.08 | 10.01 | 9.84 | 9.07 |
| packetclock | self_qkv | 10.02 | 9.98 | 9.82 | 9.02 |
| packetclock | mlp_up_gelu | 9.98 | 9.89 | 9.74 | 8.97 |
| packetclock | cross_out | 4.78 | 4.83 | 4.69 | 4.36 |
| packetclock | self_out | 4.77 | 4.82 | 4.70 | 4.36 |
| packetclock | cross_query | 4.83 | 4.76 | 4.67 | 4.28 |
| packetclock | mlp_norm | 4.55 | 4.53 | 4.43 | 4.09 |
| packetclock | cross_norm | 4.55 | 4.52 | 4.43 | 4.09 |
| packetclock | self_norm | 3.74 | 3.73 | 3.66 | 3.38 |
| packetclock | cross_softmax | 2.92 | 2.91 | 2.85 | 2.64 |
| packetclock | self_score | 2.27 | 2.39 | 2.39 | 4.72 |
| packetclock | self_softmax | 1.93 | 2.00 | 1.96 | 2.12 |
| packetclock | score_vocab | 1.84 | 1.84 | 1.81 | 1.65 |
| packetclock | self_values | 1.42 | 1.72 | 3.44 | 8.18 |
| packetclock | last_norm | 0.12 | 0.12 | 0.11 | 0.10 |
| packetclock | embed | 0.04 | 0.04 | 0.04 | 0.03 |

## Fuse probability production into V consumers

`2264504bae` · [raw results](../results/optimization/locality.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6232.6 | 6254.2 | 6394.4 | 6905.3 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6233.3 | 6253.2 | 6387.9 | 6906.2 | +0.00% | +0.00% |
| resident | portable | 1 | 71 | 3 | 4798.9 | 4822.7 | 4865.4 | 5177.8 | +23.46% | +22.89% |
| resident | portable | 2 | 71 | 3 | 4800.4 | 4821.2 | 4869.7 | 5178.8 | +23.38% | +22.90% |
| probs | resident | 1 | 72 | 3 | 4149.4 | 4163.6 | 4181.8 | 4384.4 | +13.86% | +13.54% |
| probs | resident | 2 | 72 | 3 | 4149.2 | 4161.2 | 4181.9 | 4380.9 | +13.91% | +13.56% |
| preload | resident | 1 | 64 | 4 | 4878.7 | 4899.2 | 4981.5 | 5385.2 | -2.02% | -4.00% |
| preload | resident | 2 | 64 | 4 | 4878.2 | 4901.3 | 4981.5 | 5387.2 | -1.98% | -4.02% |
| triple | resident | 1 | 71 | 3 | 4551.6 | 4582.5 | 4630.2 | 4892.9 | +5.07% | +4.84% |
| triple | resident | 2 | 71 | 3 | 4551.4 | 4582.4 | 4628.8 | 4893.6 | +5.07% | +4.95% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| resclock | cross_values | 15.82 | 15.74 | 15.45 | 14.29 |
| resclock | mlp_down | 15.06 | 14.98 | 14.72 | 13.66 |
| resclock | cross_score | 13.43 | 13.39 | 13.12 | 12.14 |
| resclock | self_qkv | 9.65 | 9.59 | 9.45 | 8.76 |
| resclock | mlp_up_gelu | 9.57 | 9.54 | 9.37 | 8.63 |
| resclock | cross_out | 4.68 | 4.66 | 4.59 | 4.22 |
| resclock | self_out | 4.70 | 4.65 | 4.57 | 4.30 |
| resclock | cross_query | 4.62 | 4.64 | 4.50 | 4.10 |
| resclock | mlp_norm | 4.37 | 4.33 | 4.28 | 3.95 |
| resclock | cross_norm | 4.36 | 4.32 | 4.27 | 3.94 |
| resclock | self_norm | 3.60 | 3.57 | 3.51 | 3.24 |
| resclock | cross_softmax | 2.83 | 2.79 | 2.77 | 2.54 |
| resclock | self_score | 2.18 | 2.30 | 2.31 | 4.56 |
| resclock | self_softmax | 1.87 | 1.92 | 1.87 | 2.04 |
| resclock | score_vocab | 1.78 | 1.78 | 1.74 | 1.60 |
| resclock | self_values | 1.36 | 1.65 | 3.32 | 7.93 |
| resclock | last_norm | 0.11 | 0.11 | 0.11 | 0.10 |
| resclock | embed | 0.04 | 0.04 | 0.04 | 0.03 |

## Input vector stores, V work distribution and a third wave

`8cc7c6b6db` · [raw results](../results/optimization/issue.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6231.5 | 6253.6 | 6392.8 | 6905.1 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6231.9 | 6250.4 | 6394.2 | 6902.0 | +0.00% | +0.00% |
| probs | portable | 1 | 72 | 3 | 4148.5 | 4159.3 | 4182.9 | 4378.0 | +34.03% | +33.43% |
| probs | portable | 2 | 72 | 3 | 4144.6 | 4158.0 | 4181.5 | 4378.3 | +34.05% | +33.48% |
| vectors | probs | 1 | 72 | 3 | 4204.6 | 4215.7 | 4241.2 | 4439.6 | -1.38% | -1.41% |
| vectors | probs | 2 | 72 | 3 | 4205.5 | 4216.9 | 4238.6 | 4440.8 | -1.42% | -1.47% |
| spread | probs | 1 | 72 | 3 | 4208.8 | 4219.1 | 4241.1 | 4442.1 | -1.45% | -1.46% |
| spread | probs | 2 | 72 | 3 | 4208.4 | 4215.7 | 4240.8 | 4443.9 | -1.46% | -1.54% |
| wave3 | probs | 1 | 72 | 3 | 3946.0 | 3970.8 | 3993.2 | 4142.8 | +4.71% | +4.53% |
| wave3 | probs | 2 | 72 | 3 | 3944.0 | 3969.6 | 3992.2 | 4142.3 | +4.69% | +4.53% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| probclock | mlp_down | 16.13 | 16.04 | 15.98 | 15.22 |
| probclock | cross_score | 14.38 | 14.36 | 14.23 | 13.54 |
| probclock | self_qkv | 11.57 | 11.50 | 11.44 | 10.86 |
| probclock | cross_values | 11.46 | 11.44 | 11.34 | 10.76 |
| probclock | mlp_up_gelu | 10.25 | 10.22 | 10.13 | 9.62 |
| probclock | cross_query | 5.94 | 5.96 | 5.93 | 5.63 |
| probclock | self_out | 5.03 | 5.05 | 5.01 | 4.72 |
| probclock | cross_out | 4.96 | 4.93 | 4.91 | 4.66 |
| probclock | mlp_norm | 4.73 | 4.70 | 4.69 | 4.45 |
| probclock | cross_norm | 4.73 | 4.69 | 4.67 | 4.43 |
| probclock | self_norm | 3.85 | 3.83 | 3.81 | 3.61 |
| probclock | self_values | 2.55 | 2.74 | 3.33 | 5.47 |
| probclock | self_score | 2.34 | 2.47 | 2.49 | 5.09 |
| probclock | score_vocab | 1.89 | 1.90 | 1.87 | 1.79 |
| probclock | last_norm | 0.12 | 0.12 | 0.12 | 0.11 |
| probclock | embed | 0.04 | 0.04 | 0.04 | 0.04 |
| probclock | cross_softmax | 0.01 | 0.01 | 0.01 | 0.01 |
| probclock | self_softmax | 0.01 | 0.01 | 0.01 | 0.01 |

## Paired warps for a 5120-wide down projection

`cae9694ad0` · [raw results](../results/optimization/down.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6238.7 | 6257.9 | 6394.4 | 6911.9 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6233.3 | 6256.9 | 6396.2 | 6910.4 | +0.00% | +0.00% |
| wave3 | portable | 1 | 72 | 3 | 3950.6 | 3961.0 | 3994.9 | 4124.1 | +37.11% | +36.68% |
| wave3 | portable | 2 | 72 | 3 | 3948.1 | 3960.2 | 3993.6 | 4124.2 | +37.13% | +36.66% |
| paired | wave3 | 1 | 69 | 3 | 3756.0 | 3761.3 | 3792.4 | 3921.4 | +4.98% | +4.91% |
| paired | wave3 | 2 | 69 | 3 | 3755.4 | 3761.6 | 3790.8 | 3923.0 | +4.95% | +4.88% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| waveclock | mlp_down | 17.61 | 17.43 | 17.39 | 16.69 |
| waveclock | cross_values | 12.39 | 12.40 | 12.23 | 11.90 |
| waveclock | mlp_up_gelu | 11.77 | 11.74 | 11.62 | 11.21 |
| waveclock | self_qkv | 9.44 | 9.43 | 9.34 | 8.95 |
| waveclock | cross_score | 8.79 | 8.78 | 8.70 | 8.38 |
| waveclock | cross_query | 6.54 | 6.52 | 6.44 | 6.11 |
| waveclock | self_out | 5.52 | 5.48 | 5.44 | 5.29 |
| waveclock | cross_out | 5.50 | 5.43 | 5.42 | 5.23 |
| waveclock | mlp_norm | 5.23 | 5.19 | 5.15 | 4.95 |
| waveclock | cross_norm | 5.21 | 5.17 | 5.15 | 4.96 |
| waveclock | self_norm | 4.23 | 4.19 | 4.14 | 4.01 |
| waveclock | self_values | 2.92 | 3.17 | 3.75 | 6.03 |
| waveclock | self_score | 2.68 | 2.85 | 3.06 | 4.21 |
| waveclock | score_vocab | 1.98 | 2.00 | 1.96 | 1.89 |
| waveclock | last_norm | 0.12 | 0.12 | 0.12 | 0.11 |
| waveclock | embed | 0.05 | 0.05 | 0.05 | 0.04 |
| waveclock | cross_softmax | 0.01 | 0.01 | 0.01 | 0.01 |
| waveclock | self_softmax | 0.01 | 0.01 | 0.01 | 0.01 |

## Remaining synchronization bottlenecks

`5ad5367209` · [raw results](../results/optimization/barriers.json)

| Build | vs | Round | Regs | CTAs/SM capacity | p=4 µs | p=32 µs | p=128 µs | p=447 µs | Median reduction | Worst reduction |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| portable | portable | 1 | 72 | 3 | 6240.0 | 6256.3 | 6392.4 | 6907.3 | +0.00% | +0.00% |
| portable | portable | 2 | 72 | 3 | 6239.3 | 6250.6 | 6393.1 | 6906.1 | +0.00% | +0.00% |
| paired | portable | 1 | 69 | 3 | 3756.0 | 3780.2 | 3788.6 | 4017.3 | +40.27% | +39.58% |
| paired | portable | 2 | 69 | 3 | 3753.1 | 3776.6 | 3790.0 | 4019.2 | +40.28% | +39.58% |
| early | paired | 1 | 65 | 3 | 3261.7 | 3295.2 | 3303.8 | 3520.4 | +12.81% | +12.37% |
| early | paired | 2 | 65 | 3 | 3259.7 | 3296.6 | 3304.9 | 3524.6 | +12.75% | +12.31% |
| private | early | 1 | 70 | 3 | 2960.1 | 2988.5 | 2997.8 | 3227.0 | +9.25% | +8.33% |
| private | early | 2 | 70 | 3 | 2959.4 | 2988.9 | 2998.1 | 3225.3 | +9.25% | +8.49% |
| self | paired | 1 | 72 | 3 | 3460.8 | 3642.2 | 4127.3 | 6175.2 | -2.64% | -53.72% |
| self | paired | 2 | 72 | 3 | 3460.1 | 3639.9 | 4127.0 | 6172.2 | -2.64% | -53.57% |

**Diagnostic: median fraction of local cycles per step (%)**, ten observations per position. CTA 0 only; timestamps on a separate instrumented binary include synchronization. The final vocabulary stamp is before the kernel drains. These are not timings.

| Build | Phase | p=4 | p=32 | p=128 | p=447 |
| --- | --- | --- | --- | --- | --- |
| pairclock | mlp_up_gelu | 13.83 | 13.71 | 13.69 | 12.96 |
| pairclock | mlp_down | 11.08 | 11.25 | 10.96 | 12.25 |
| pairclock | cross_score | 10.35 | 10.25 | 10.24 | 9.66 |
| pairclock | cross_values | 9.75 | 9.64 | 9.62 | 9.03 |
| pairclock | self_qkv | 9.35 | 9.26 | 9.23 | 8.62 |
| pairclock | self_out | 6.44 | 6.49 | 6.44 | 6.09 |
| pairclock | cross_out | 6.45 | 6.45 | 6.42 | 6.20 |
| pairclock | cross_query | 6.36 | 6.41 | 6.27 | 6.08 |
| pairclock | cross_norm | 6.18 | 6.10 | 6.11 | 5.75 |
| pairclock | mlp_norm | 6.14 | 6.07 | 6.08 | 5.72 |
| pairclock | self_norm | 4.88 | 4.81 | 4.84 | 4.55 |
| pairclock | self_values | 3.46 | 3.67 | 4.00 | 5.85 |
| pairclock | self_score | 3.15 | 3.33 | 3.60 | 4.86 |
| pairclock | score_vocab | 2.33 | 2.32 | 2.30 | 2.17 |
| pairclock | last_norm | 0.15 | 0.15 | 0.15 | 0.14 |
| pairclock | embed | 0.06 | 0.05 | 0.05 | 0.05 |
| pairclock | self_softmax | 0.01 | 0.01 | 0.01 | 0.01 |
| pairclock | cross_softmax | 0.01 | 0.01 | 0.01 | 0.01 |
