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
