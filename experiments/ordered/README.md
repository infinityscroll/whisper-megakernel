# Ordered Whisper: what the development captures can establish

**No existing full-grid barrier is a free deletion under the ordered ownership map.** The useful work distribution changes substantially while the aggregate barrier counter barely changes. See [EVIDENCE.md](EVIDENCE.md) for the measured values, sample counts, positions and revision IDs. These are Board B development results, not desktop qualification or end-to-end latency.

At positions 4, 32, 128, 447, respectively, self-score work touches 13, 83, 323, 564 of 564 CTAs; CTA0 self-score intervals increase from 252 to 436 kcycles per step. NCU barrier stalls instead range from 59.51 to 59.79% of active warps. These are **different experiments**. Do not attribute that percentage to self attention, to grid waits alone, or to recoverable elapsed time. It includes CTA synchronization, e.g. `block_reduce` (lines 31–43) and paired down. A CTA without rows still participates in the grid protocol; static assignments are neither measured idle cycles nor utilization. The MLP up tail is real in the assignment (76 CTAs own twice the usual rows), but neither this nor the 244 CTAs without down rows measures the tail's latency.

`WMK_STAMP` (`csrc/decoder.cu:13`) records CTA0 thread 0 only. `bench/ladder.py:18–31,103–114` sums like phases over layers. Work, memory waits, stamp overhead and any trailing synchronization are inseparable. There is no pre/post-sync pair. `score_vocab` ends at the observer thread, not at grid completion. In `mlp/order-v-even.json` the clock build has 55 vs ordered 70 registers/thread and a reported 4 vs 3 active blocks/SM capacity; grid size is unchanged. Even matching geometry does not make these probes event timings. The p32 counter clip is natural while one of two clock clips is forced. Both later positions are forced. No protected data were needed.

## Publication and reuse audit

For this full ordered width-1280 specialization, 1 embedding publication + 32 × 10 per-layer grid calls = **321** (independently checked against the four `p*.json` source models). Line references use the SHA-pinned checkout in `waits.py`, not a claim of binary equivalence across revisions.

|Producer → consumer|Why / where|
|---|---|
|Embedding → first norm|Five CTAs write disjoint parts of `x`; each participating norm CTA needs all of it (452–470).|
|Self QKV / cross Q → respective scores (2)|Distributed Q and newly appended self K must be visible to arbitrary score warps. The same self publication covers appended V for later (200–215, 471–485).|
|Scores → local probabilities + values (2)|Score warps write shared global scratch across CTAs. Each consumer needs a head's complete score row (237–304, 318–343).|
|Context → output projection (2)|Only 40 CTAs produce context tiles; every output dot spans the full vector (370–392). This boundary also retires score readers before future scratch reuse.|
|Self and cross residual → next norm (2)|The 160 output CTAs update distinct `x` rows; the next norm reads all rows (476–492).|
|Up + GELU → paired down (1)|Every down row consumes the distributed 5120-element `tmp` (493–515).|
|Down + residual → next layer or final norm (1)|Complete hidden vector needed, including before final norm (516–524). Only a nonfinal kernel range end substitutes same-stream kernel ordering: 318 grid calls for group8, 290 for layerwise or graph32; not a deletion inside a continuing range.|

**Already combined:** private norms publish via `__syncthreads()` only (97 sites per step including final; 58–103). Preserve CTA ordering for shared buffers. `fused_probabilities` computes softmax inside each value CTA; `*_softmax` clock rows are near-empty stamp gaps, not the cost of softmax. Up/GELU and down/residual already share row owners. Independent local epilogues do not justify bypassing the next grid publication.

## One bounded future experiment, not a candidate change

Only for the first layer with local early norm, keep the existing unique global `x` writers, but **form the first norm's input privately** from immutable token embedding and position in each consuming CTA, with the identical bounds check, add and half rounding before widening into `vals`. Never read global `x` in this first norm. Keep the local norm barrier and QKV grid sync; it then publishes both `x` and QKV before the first global residual read. Nonconsumers still reach that sync. Subsequent layers and nonzero range starts are untouched. This combines two publications without new cross-CTA dependencies, assuming the usual immutable inputs and disjoint hidden storage. The CPU ownership test checks coverage, not CUDA memory ordering or arithmetic parity.

**Low upside:** removes just one call; the whole observed embedding interval is ~4.6 kcycles out of ~7,300–7,800, not a savings estimate. Replicated embedding loads and register pressure may outweigh it. No case here for changing the frozen study. Actual per-site wait attribution would require a separate diagnostic with within-CTA entry/exit deltas across all CTAs, instrument overhead controls and independent uninstrumented timings. Any implementation needs parity and race/synchronization checks; none was run.

## Reproduce offline

Start at the checkout root:

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
ROOT=$PWD
cd experiments/ordered
python3 -BS waits.py "$ROOT" | diff -u EVIDENCE.md -
python3 -BS test_waits.py "$ROOT" -v
```

Five tests passed, including real-data table regeneration, duplicate/missing sample rejection, independent assignment enumeration and abstract private-input coverage. Inputs: `csrc/decoder.cu`, `results/live/board-b/{schedule-controls/{counters,p4,p32,p128,p447},mlp/order-v-even}.json`. The source hash guard requires manual review if the kernel changes. No device, model, new capture or tuning.


# Future-only experiment: match the shared probability layout to VALUES8

[packed.patch](packed.patch) is a default-off CUDA C++ proposal, not applied, compiled or timed. The patch also adds a trial-only CMake switch and a reported `trial_pack_cross_probs` flag. No release symlink is written by its build script. It changes **only CTA-local storage order and retrieval** for production cross attention. No additional allocation, launch, grid sync, occupancy override, global layout, input conversion, or fixture path change is intended. No study candidate was changed.

## Why this phase

`results/live/board-b/mlp/order-v-even.json` (development revision `5d1b2d1d…`) reports `cross_values` as the highest median cycle phase for every sampled position; median shares of the sum of reported phases were 17.18%, 16.91%, 16.61%, 15.93% at p=4/32/128/447 (10 clock observations each). This includes fused softmax and the grid rendezvous, not just V loads. The clock build used 55 registers vs ordered 70; both launched 564 CTAs. These are observer results, not event-time attribution. Only 40 CTAs own V tiles. This proposal targets work on those CTAs, not idle CTA count. **Probability loads specifically are a hypothesis**, not an established hardware bottleneck.

Current V is loaded eight half values at once but probabilities are strided by eight half values. The proposed final softmax store transposes each full 64-position chunk. Each warp can then issue one uniform 16-byte shared PTX load per chunk. Per layer, 40×1500 scalar warp reads become 40×(8×23 vector + 28 scalar) = 8,480 source-level warp reads instead of 60,000. Same useful bytes. No claim about SASS, transactions or speed; wide shared broadcasts can split into wavefronts, transposed stores can cost extra, and register pressure or the memory clobber can defeat scheduling.

## Invariants and tests

- For any positive admitted grid G, tile i in 0..39 belongs only to block i mod G at iteration floor(i/G). Lane l owns column 32i+l, head floor(i/2). Warp g owns group g. A new tile cannot reuse shared data until the existing end-of-tile barrier. Extra blocks still participate in grid sync. Admission remains `inspect` on the actual symbol, not an assumed SM count.
- The score buffer is global, distinct from the local half output. Existing max, denominator tree, exp, division, and `h` rounding are unchanged. For t=64c+8u+g the single producer stores at 64c+8g+u, an involution on each full chunk. The barrier publishes all half values. Warp g reads aligned bytes at 2(64c+8g); low then high half of word j correspond to u=2j,2j+1, exactly matching the existing packed V words. Positions 1472..1499 stay scalar, natural order, without padding. No zero test.
- By induction from positive FP32 zero, every `fmaf` has identical ordered arguments and predecessor for each (column,g). The original block scratch stores, g=0 then additions g=1..7, and final `h` remain. This is a source operation-order argument under identical FP compilation, not a GPU bitwise result. No NaN canonicalization assumption is needed for the bit-transport test.
- `prove.py` independently models that mapping (not a CUDA parser), enumerates all 1,920,000 V offsets in one layer, tests every half payload in both word positions, and checks ownership including repeated tiles and grid 564. It rejects five wrong schedules. Exact dyadic counterexamples show why reassociation or deferring the probability cast can change a final half from zero to 2^-12. [packed-evidence.txt](packed-evidence.txt) records the run.

From the original whisper-megakernel checkout:

```sh
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1
D=experiments/ordered
git apply --check "$D/packed.patch" && python3 -BS "$D/prove.py"
```

## Future gates, not performed

1. Separately build stock, disabled and enabled ordered SM120. Compare SASS (including disabled control), PTXAS spills/registers, actual active blocks ≥3, unchanged shared size, single direct cooperative launch and unchanged barrier count. Check for wide LDS and retained FFMA order, and investigate any changed rounding or occupancy before timing.
2. On authorized development-only synthetic inputs compare internal half contexts, outputs, KV and traces bitwise, including zeros, ties and tail impulses. Run memcheck, racecheck and synccheck. Never lower the grid factor to obtain admission.
3. Compare alternating paired uninstrumented event timings at p=4/32/128/447, then separate observer phase cycles and shared load/store instruction counts, wavefronts, bank conflicts, short scoreboard stalls. Reject on mismatch, regression or no reproducible whole-step benefit. No inference from source counts alone.


### Future build commands (not executed)

Use a disposable Linux extraction and the authorized development device, **not** the measured checkout. First reproduce the strict unmodified control. Then for a distinct ordered trial:

```bash
set -euo pipefail
export WMK_ROLE=development WMK_PRESET=ordered
study=$(mktemp -d)
git archive HEAD | tar x -C "$study"
git rev-parse HEAD > "$study/.revision"
cd "$study"
git apply --no-index experiments/ordered/packed.patch
scripts/setup.sh gpu
for mode in off on; do
    WMK_TRIAL="prob-$mode" scripts/build.sh
    grep -m1 -F -- '-DWMK_PACK_CROSS_PROBS=' ".build/trial-prob-$mode/build.log" || exit 3
done
```

The reported `.revision` identifies the **base** only. Record the patch and resulting file digests separately. These two trial binaries are not eligible for release or performance claims. They must not be linked into `.build/current`. A successful build alone does not run the required new hardware gates.
