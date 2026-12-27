#!/usr/bin/env bash
# Produce a self-identifying snapshot without a Git remote, private caches or credentials.
set -euo pipefail
cd "$(dirname "$0")/.."
git diff --quiet && git diff --cached --quiet || { echo 'commit tracked changes first' >&2; exit 1; }
rev=$(git rev-parse HEAD)
mkdir -p .artifacts
out=$(mktemp -d "$PWD/.artifacts/bundle.XXXXXXXX")
file="whisper-megakernel-${rev:0:12}.tar.gz"
git archive --prefix=whisper-megakernel/ --format=tar.gz --add-virtual-file="whisper-megakernel/.revision:$rev" -o "$out/$file" HEAD -- .github .gitignore CMakeLists.txt LICENSE README.md THIRD_PARTY.md VALIDATION.md bench examples csrc docs manifests pyproject.toml python results scripts tests
cd "$out"
[[ $(tar -xOf "$file" whisper-megakernel/.revision) = "$rev" ]]
shasum -a 256 "$file" > "$file.sha256"
shasum -a 256 -c "$file.sha256"
printf '%s/%s\n' "$out" "$file"
