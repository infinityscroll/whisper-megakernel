#!/usr/bin/env bash
# Copy a source-only git archive to an ALREADY RUNNING, explicitly authorized VM.
# No credential forwarding, provisioning, deletion or upload of ignored/local files.
set -euo pipefail
cd "$(dirname "$0")/.."
vm=${1:?provide the existing VM id, or --local to check the bundle}
git diff --quiet && git diff --cached --quiet || { echo 'commit changes first' >&2; exit 1; }
rev=$(git rev-parse HEAD)
mkdir -p .artifacts
pkg=$(mktemp -d "$PWD/.artifacts/source.XXXXXXXX")/source.tar.gz
git archive --format=tar.gz -o "$pkg" HEAD -- .github .gitignore CMakeLists.txt bench examples csrc results/optimized/demo.json manifests pyproject.toml python scripts tests
hash=$(shasum -a 256 "$pkg" | cut -d ' ' -f1)
echo "$rev  $hash  $pkg"
[[ $vm != --local ]] || exit 0
lor vm cp "$pkg" "$vm:wmk-$rev.tar.gz"
lor vm exec --no-with-connections --vm-id "$vm" --command "set -eu; echo '$hash  wmk-$rev.tar.gz' | sha256sum -c -; mkdir wmk-$rev; tar xzf wmk-$rev.tar.gz -C wmk-$rev; echo '$rev' > wmk-$rev/.revision"
