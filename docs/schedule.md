# A resident grid on desktop Blackwell

We use a regular grid-stride work assignment, not block-to-SM identity, SM-local progress flags, sleep loops or a custom barrier. Inspired by [Hazy Research's scheduling discussion](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles), the first schedule keeps a whole grid available and redistributes work at each phase. Unlike the [Nemotron 3.5 Transcribe paper, §§3 and 5](https://arxiv.org/html/2611.20095v1), this does not select fusion regimes. Its single launch spanned **prefill**. Its decoder used layer-by-layer launches. Neither that result nor any Hopper example predicts this experiment.

`inspect` selects the typed kernel and queries the actual device, compute capability, cooperative support, warp size, function attributes and occupancy. The fixed initial policy requests one 256-thread CTA per reported SM, with zero dynamic bytes. The CUDA occupancy bound is `active blocks per SM × measured SM count`; zero capacity or excess grid fails before launch. If shared bytes exceed 48 KiB the code checks the reported opt-in limit and sets the dynamic allocation attribute before asking for occupancy. A plan's configuration is immutable. Runtime reports, not model-name guesses, determine actual resources. Never assume a particular SM count or even the same L2 across SM 120 devices.

| Phase | Ownership | Grid barriers |
|---|---|---:|
| Gather | one thread per hidden coordinate | 1 at entry only |
| Self | CTA 0 norm; warp per Q/K/V row; warp per head-key; CTA per softmax head; CTA per 32 V output channels; warp per output row + residual | 6 |
| Cross | as self, but only Q projection and all 1,500 audio keys | 6 |
| MLP | CTA 0 norm, warp per expansion row + exact GELU, warp per down row + residual | 3 including handoff |
| Final | CTA 0 norm, warp per vocabulary row, no padded vocabulary | 1 at exit only |

All CTAs reach each `grid.sync()`, even with no assigned work. The three grid barriers inside each attention helper separate scoring, normalization and weighted values. The full launch has `1 + 32×15 + 1 = 482` grid barriers. For 32 launches, 31 internal handoffs are instead provided by same-stream ordering (451 in-kernel barriers). Hidden memory is already needed for cooperative normalization; no artificial copy or spill on the full path. Each GEMV warp accumulates two independent FP32 lanes over half2 reads and then reduces by fixed descending shuffles. A short last row group leaves idle warps, not invalid lane loads.

The cross score stage has 30,000 head-key jobs, not just 20. Softmax has 20 CTAs; weighted values have 40 tiles, each with eight warps walking disjoint positions and combining partials in warp order. This intentionally exposes low parallelism to profiling. The 1,280–5,120-wide dense rows are multiples of 64; the 51,866-row vocabulary is not a multiple of the grid. Scratch uses one norm, one Q, one context vector and `max(4W, heads × max(audio,capacity))` shared-lifetime **global** half elements, plus the hidden vector. Within a CTA, the same 256 FP32 shared slots serve normalization, softmax and V reduction. No cross-step initialization is needed. Debug capture adds a separate hidden array but does not change launch count.

See [cooperative groups](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cooperative-groups.html), [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html), [capability tables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/compute-capabilities.html). SM 120 is not SM 100. No cluster launch cancellation, TMEM, tcgen05, WGMMA, low-precision substitute or multi-GPU protocol.
