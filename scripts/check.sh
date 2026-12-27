#!/usr/bin/env bash
#
# Run the checks of CI, except for the job `package`. The jobs `fmt`, `test` and
# `msrv` of .github/workflows/ci.yml call this script, so the commands and their
# flags are written down here only.
#
#   scripts/check.sh            all three groups
#   scripts/check.sh GROUP...   the named groups: fmt, test, msrv
#
# A check that passes takes one line; one that fails is followed by its output.
# The other checks still run, and the exit status is 1 if any of them failed.
#
# Without the toolchain of the minimum supported Rust version the check `msrv`
# is skipped. It fails instead when the group is named, as CI does.

# No `set -e`: a check that fails must not end the script. The script has to
# run with bash 3.2, the version of macOS.
set -uo pipefail

usage() {
    echo "usage: scripts/check.sh [fmt|test|msrv]..." >&2
    exit 2
}

cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

# The fixtures are in the repository: an oracle test that does not find them
# must fail instead of skipping.
export MXPFIT_REQUIRE_FIXTURES=1

# The variable would replace the flags of .cargo/config.toml, among them the
# one that turns the warnings of rustdoc into errors.
unset RUSTDOCFLAGS

log=$(mktemp) || exit 1
trap 'rm -f "$log"' EXIT

failed=()

# check NAME COMMAND...: run the command and report the result under the name.
check() {
    local name=$1
    shift
    if "$@" >"$log" 2>&1 </dev/null; then
        echo "ok       $name"
    else
        echo "FAILED   $name: $*"
        cat "$log"
        failed+=("$name")
    fi
}

group_fmt() {
    check "format" cargo fmt --check
}

group_test() {
    check "clippy" cargo clippy --all-targets --locked -- -D warnings
    check "tests" cargo test --locked
    check "documentation" cargo doc --no-deps --locked
    check "benchmarks" cargo bench --no-run --locked
}

# Print the name of an installed toolchain of a Rust version. That of 1.85 may be
# installed as `1.85` or, as CI does, under the full version, such as `1.85.1`.
installed_toolchain() {
    rustup toolchain list 2>/dev/null |
        sed -n "s/^\(${1//./\\.}\(\.[0-9]*\)\{0,1\}-[^ ]*\).*/\1/p" |
        head -n 1
}

group_msrv() {
    local version toolchain
    version=$(sed -n 's/^rust-version *= *"\(.*\)".*/\1/p' Cargo.toml)
    toolchain=$(installed_toolchain "$version")
    if [ -z "$version" ]; then
        echo "FAILED   msrv: no rust-version in Cargo.toml"
        failed+=("msrv")
    elif [ -n "$toolchain" ]; then
        check "msrv" rustup run "$toolchain" cargo check --lib --locked
    elif [ "$msrv_may_skip" = no ]; then
        echo "FAILED   msrv: the toolchain $version is not installed"
        failed+=("msrv")
    else
        echo "skipped  msrv: install the toolchain with" \
            "\`rustup toolchain install $version --profile minimal\`"
    fi
}

msrv_may_skip=no
if [ $# -eq 0 ]; then
    msrv_may_skip=yes
    set -- fmt test msrv
fi

for group in "$@"; do
    case $group in
        fmt | test | msrv) ;;
        *) usage ;;
    esac
done

for group in "$@"; do
    "group_$group"
done

if [ ${#failed[@]} -gt 0 ]; then
    printf '\nFailed checks:'
    printf ' %s' "${failed[@]}"
    printf '\n'
    exit 1
fi
