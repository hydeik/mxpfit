#!/usr/bin/env bash
#
# Compares the fits and the truncations of the working tree with those of a
# commit, bit for bit:
#
#     tools/compare/compare.sh [commit]      # `master` by default
#
# The exit status is 0 when every result is the same. main.rs tells what is
# compared, and for which inputs.
#
# The working tree is compared as it is, with changes that are not committed.
# Both sides are built with the dependencies of the Cargo.lock of the working
# tree, and with the features either side asks for, so a change of a dependency
# does not show. The public API of the commit has to be that of the working
# tree as far as main.rs uses it. The variants `FastI` and `FastII` of `Espira`
# are the exception: without them in the commit they are not compared. The output
# names what was left out, and the exit status is that of the rest.
#
# The files of a run are in a temporary directory, the build is in
# target/compare/.

set -euo pipefail

if [ $# -gt 1 ] || [[ "${1-}" == -* ]]; then
    echo "usage: $0 [commit]" >&2
    exit 2
fi

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
if ! commit=$(git -C "$root" rev-parse --verify --quiet "${1:-master}^{commit}"); then
    echo "$0: '${1:-master}' is not a commit" >&2
    exit 2
fi

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

# `-m` sets the time of the files to now. With the time of the commit, cargo
# would take the baseline of an earlier run for up to date.
mkdir "$work/baseline"
git -C "$root" archive "$commit" | tar -x -m -C "$work/baseline"

# Two packages of one name need different versions to share a lockfile.
sed '/^\[package\]/,/^\[dependencies\]/ s/^version *=.*/version = "0.0.0-baseline"/' \
    "$work/baseline/Cargo.toml" > "$work/Cargo.toml.baseline"
mv "$work/Cargo.toml.baseline" "$work/baseline/Cargo.toml"
if ! grep -q '^version = "0.0.0-baseline"$' "$work/baseline/Cargo.toml"; then
    echo "$0: no version found in the Cargo.toml of $commit" >&2
    exit 2
fi

cat > "$work/Cargo.toml" <<MANIFEST
[package]
name = "compare"
version = "0.0.0"
edition = "2024"
publish = false

[[bin]]
name = "compare"
path = '$root/tools/compare/main.rs'

[dependencies]
baseline = { package = "mxpfit", path = "baseline" }
candidate = { package = "mxpfit", path = '$root' }

[workspace]
exclude = ["baseline"]
MANIFEST
cp "$root/Cargo.lock" "$work/Cargo.lock"

echo "baseline:  $(git -C "$root" log -1 --format='%h %s' "$commit")"
echo "candidate: the working tree"
cargo run --release --quiet --manifest-path "$work/Cargo.toml" --target-dir "$root/target/compare"
