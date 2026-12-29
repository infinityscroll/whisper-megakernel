# Try the screened Whisper experiment on a local file

**Opt-in development example. This CLI itself has only been CPU-tested with mocks and an offline receipt check.** It reuses the [two-file study](speech.md), not an installed preset. It does not change `doctor`, the library or any default. For ordinary use see the [checked resident client](../../docs/resident.md). This example makes no speed, WER or release claim.

## Prerequisites

Use a trusted, isolated CPython 3.12 environment on the same Linux x86-64 **RTX PRO 6000 Blackwell Server Edition** host used for your fresh study. Install the study dependencies in the environment itself, including Torch `2.15.0+cu132`; `-I` ignores `PYTHONPATH` and the user site. Keep the full checkout, its unchanged `.revision` file from the study, `codegen.json`, the original pinned OpenAI large-v3 checkpoint and both original debug FLACs. No downloads or alternative checkpoints are supported.

First follow the [build and screen instructions](README.md#reproduce-from-the-repository-root) with all six arms in the given order, then complete [speech.py](speech.md) on that build. Use **your own** trusted artifacts outside the checkout:

- `--build`: the `build.py` directory, including `build.json` and all six host extensions.
- `--screen`: the original **full** `synth.py` result, not the smoke run or the nested copy.
- `--speech`: the completed `speech.py` directory, including its `screen/` copy.

Never point these flags at someone else's binaries or receipts. Hash checks bind the build to your run, not to an independent signer. The script loads executable native code. It cannot establish the provenance or age of a self-consistent set of files. Do not change them while it runs.

## Use

Pass one or more trusted, self-contained local audio files, each a nonempty English window of at most 30 seconds after conversion to 16 kHz mono. Do not pass streams, playlists or URLs; the example does not chunk audio. Use absolute study paths. Keep the same native-library environment as the study.

```bash
T=/absolute/your-completed-trial  # from scripts/cross-stream.sh
W="$T/source"
B="$T/build"
R="$T/receipts"
export WMK_DATA=/absolute/data WMK_ROLE=development WMK_PRESET=ordered
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
python -IB "$W/experiments/cross_stream/try_file.py" \
  --build "$B" --screen "$R/full" --speech "$R/speech" -- one.wav two.flac
```

One model stays resident for the invocation. Calls run sequentially in argument order. Standard output is one JSON object per caller file with `text`, `stop_reason`, `decisions` and `truncated`. Treat it as sensitive. No debug transcript, file path or token list is printed. `length` is a valid result: all 224 decisions were used without EOT and the text may be incomplete. EOT at decision 224 is still `eot`. A failed check or decode exits nonzero without fallback; already emitted lines remain valid for the preceding files.

## Admission

The script rechecks the actual binaries and both complete receipts. It requires `selected` from the synthetic rule, then the existing two-file `clears_descriptive_floor` flag for both `selected_short` and `selected_candidate` against `base_short`. It never chooses an arm from file times. It serves only the joint `selected_candidate` path, not a CPU-only change. Rejection means stop, not try a different arm.

Before caller audio, it checks host, source, dependency, asset and revision identities, repeats the **419-case** CPU mel gate and requires the same gate digest. It then uses the study's verified model loader, checks both actual plans and packed weights, replays stock and joint paths on the two debug files and checks tensor and decision hashes against the study. A no-capture filter audit and hook checks precede caller use. These checks can dominate startup. Matching debug clips is not a guarantee about another recording.

CPU tests from the repository root (NumPy required; no model or audio):

```bash
CUDA_VISIBLE_DEVICES='' PYTHONPATH="$PWD/python:$PWD" python -BP -m unittest experiments.cross_stream.test_try_file -v
```
