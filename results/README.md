# Evidence map

**No RTX 5090 data.** The report at `docs/report.md` is for the desktop target only. The sibling directories below are from one NVIDIA RTX PRO 6000 Blackwell Server Edition on Linux. They are distinct binaries and sessions of measurement within one allocation. Do not combine their rows. Raw hypotheses are retained, including punctuation, whitespace, stops and mismatches.

* `cpu-integration.json`: checkpoint-free, optional check of the actual OpenAI text decoder and installed filters on CPU. The default test suite has no PyTorch dependency.
* `development/`: initial half2 binary `950875c9…`, source `c8c50b0`. The local verifier revision `0dd6acc` was used on the unchanged raw captures after accounting for upstream prefill overlap. The earlier rejection summaries are in `development/failed/`. The calibration speaker was captured before the candidate check and has its own provenance. `development/trials.json` is a separate gated two-round diagnostic with per-build binary hashes and hardware attributes.
* `development/failed/w128-chain.json`: the isolated screen's best candidate failed the chain. No tuning on test-clean, no increase in tolerance and no headline speed claim from this build.
* `selected/`: retained half2 implementation rebuilt and rechecked after the trials. The original debug inputs are shared by checksum. Both runs have `controls/` (four control modes), `fusion/` (the interleaved three-mode comparison and same-state events), `correctness.json`, proof summaries `trace-*.json`, token logs under `traces/`, `demo.json`, a separate CUPTI prefill audit, `bandwidth.json`, hardware/software metadata and profile counters. A deliberately negative test is expected to have `status: FAIL`; it is not a transcription proof.

## Private evidence on the original workstation

`artifacts.json` lists relative paths, byte counts and SHA-256. These are local archives, **not** repository downloads. `.venv/bin/python scripts/check_artifacts.py` verifies every archive and every per-clip replay index, without extracting weights. Each archive has a local `.files` listing and `.sha256` file. The Python source, published raw JSON and manifests suffice to reproduce the measurements on a suitable machine; check out the relevant source revision to reproduce a specific implementation. `scripts/report.sh` regenerates reports without reading the archives.

| Archive stem | Content |
|---|---|
| `first` | First build and SASS, smoke, synthetic positive and rejected probes, installed stack, sanitizer and early profiler errors |
| `calibration` | Manual calibration tensors, early data and model checks, failed PyAV and pre-correction mel runs, corrected smoke and controls |
| `debug-replays` | Two frozen debug clip replays including immutable cross KV once per clip and p=4/32/128/447 inputs |
| `trace-first` | Initial real Nsight reports, SQLite and first, failed prefill accounting |
| `original` | First paired comparison, raw proof inputs, build products, logs and prefill diagnosis |
| `counters` | Nsight Compute report and both original profiler attempts |
| `trials` | Five builds, their compiler and SASS reports and paired screening output |
| `rejected` | Isolated 128-bit candidate's failed full validation and compiled binary |
| `retained` | Final development rebuild, sanitizer and run logs, raw captures, paired timings, profile and source snapshot |

The uncompressed NPZ data and logs use `repo/.runs/...` names in the archives. Use a separate scratch directory for extraction. To reconstruct the debug fixtures, extract `debug-replays` first; `repo/.runs/proven/replays` and `repo/.runs/retained/replays` refer to `../dev/replays`. Re-download public models through `python -m wmk.models` on the GPU; they are not outputs. Audio has separate hashes in `manifests/audio.json`.

`logs.tgz` holds the run checksum export and individual session logs. `diagnostics.tgz` holds the clock-lock error report; `audit.tgz` preserves the additional CUPTI diagnostic library.

## Second development session

`optimization/` holds repeated schedule screens, exact singleton comparisons, counters and early CT2 bridge results. `optimized/` holds the single frozen `ordered` binary’s diagnostics and PRO-specific measurements. Both are on one **RTX PRO 6000 Blackwell Server Edition**. Never merge the first and second development sessions. `trace-negative.json` is an intentionally rejected double launch. `trace-positive.json` is a smoke fixture, not a real proof. Real `trace-full.json` and `trace-layerwise.json` have `scope=transcription` and link the `.nsys-rep`, SQLite export, token logs, device name, revision and binary by checksum. Their raw files were parsed a second time on the Mac and the summaries compared.

- The paired `fusion/` study, `pro-debug-{0,1}` and `bridge-debug.json` use only the two tuning clips. `pro-holdout-{0,1}` are the independent six-mode file studies with a separate 32-speaker **dev-clean** set. `pro-audio-0` records the shared-input sensitivity and `bridge.json` records the diagnostic generation substitution. No `test-clean` result is included.
- `optimization/pcm.json` is lossless PCM verification on the Linux host; `optimized/sass.json` contains static counts from the exact binary. `optimized/counters.json` is the p=32 Nsight Compute measurement. Clock control was off. Different builds have distinct hashes; clock-stamped builds are excluded from event timings.
- `scripts/report.sh` regenerates all published Markdown result tables and the independent pilot SVG, using no torch or network connection. `scripts/inspect_sass.py --ordered` also checks the local binary and disassembly. Raw archives remain outside Git.

`results/artifacts.json` also lists `.artifacts/optimization/` on the original workstation. `gold.tgz` holds the second teacher's debug replay tensors. `screening.tgz` and `next-trials.tgz` contain trial binaries, SASS, initial compile/pybind incompatibilities, screen results and failed logs. `pre-proof.tgz` contains the final binary, source-only snapshot, raw proof/SQLite, attested demo, guard, bandwidth and sanitizer evidence. `diagnostics.tgz` contains the unprofiled debug comparisons and the separate counter captures. `repeat-{0,1}.tgz`, `shared.tgz` and `final.tgz` contain all validation passes, hybrid and worker-isolation records. `final.tgz` also contains the remote `run-digests.txt` and extra harness source. The second allocation's output inventory was verified file-by-file against these local archives before deletion. Never distribute these private workstation archives as part of the repository.
