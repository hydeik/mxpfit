#!/usr/bin/env bash
#
# Builds FastII of bf3d238 (`baseline`) and of the working tree (`candidate`)
# into one program and runs it with the arguments given. The way of building is
# that of tools/compare/compare.sh. With the argument `build` it only builds.

set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
work=$root/target/acceptance_166
binary=$work/target/release/acceptance_166

if [ "${1-}" != build ]; then
    exec "$binary" "$@"
fi

commit=bf3d238
rm -rf "$work/baseline"
mkdir -p "$work/baseline"
git -C "$root" archive "$commit" | tar -x -m -C "$work/baseline"
# Two packages of one name need different versions to share a lockfile.
sed '/^\[package\]/,/^\[dependencies\]/ s/^version *=.*/version = "0.0.0-baseline"/' \
    "$work/baseline/Cargo.toml" > "$work/Cargo.toml.baseline"
mv "$work/Cargo.toml.baseline" "$work/baseline/Cargo.toml"
grep -q '^version = "0.0.0-baseline"$' "$work/baseline/Cargo.toml"

cat > "$work/Cargo.toml" <<MANIFEST
[package]
name = "acceptance_166"
version = "0.0.0"
edition = "2024"
publish = false

[[bin]]
name = "acceptance_166"
path = '$root/tools/acceptance_166/main.rs'

[dependencies]
baseline = { package = "mxpfit", path = "baseline" }
candidate = { package = "mxpfit", path = '$root' }
libm = "0.2"

[workspace]
exclude = ["baseline"]
MANIFEST
cp "$root/Cargo.lock" "$work/Cargo.lock"
cargo build --release --manifest-path "$work/Cargo.toml" --target-dir "$work/target"
