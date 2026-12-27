#!/bin/sh
# Run the checks of CI locally, with the same flags.
#
#   scripts/check.sh            # every check
#   scripts/check.sh fmt test   # only the named checks
#
# The checks are: fmt, clippy, test, doc, bench, msrv. CI calls this script
# too, so the list of commands exists in one place only. The CI job
# `package` is not part of it and stays in CI.
#
# A check that passes takes one line. A check that fails is named and its
# output is shown. The script exits with an error if any check failed.
#
# The msrv check needs the toolchain of `rust-version` in Cargo.toml. When
# it is not installed the check is reported as skipped, not as passed --
# except in CI, where a missing toolchain is an error.

set -u
cd "$(dirname "$0")/.." || exit 1

all_checks="fmt clippy test doc bench msrv"
checks=${*:-$all_checks}
for check in $checks; do
    case " $all_checks " in
        *" $check "*) ;;
        *)
            echo "unknown check: $check (known: $all_checks)" >&2
            exit 2
            ;;
    esac
done

failures=""
output=$(mktemp)
trap 'rm -f "$output"' EXIT

# run <name> <command...>
run() {
    name=$1
    shift
    if "$@" >"$output" 2>&1; then
        echo "ok   $name"
    else
        echo "FAIL $name: $*"
        sed 's/^/     /' "$output"
        failures="$failures $name"
    fi
}

for check in $checks; do
    case $check in
        fmt)
            run fmt cargo fmt --check
            ;;
        clippy)
            run clippy cargo clippy --all-targets --locked -- -D warnings
            ;;
        test)
            # The fixtures are in the repository: an oracle test that does
            # not find them must fail instead of skipping.
            run test env MXPFIT_REQUIRE_FIXTURES=1 cargo test --locked
            ;;
        doc)
            # -D warnings and the KaTeX header come from .cargo/config.toml.
            run doc cargo doc --no-deps --locked
            ;;
        bench)
            run bench cargo bench --no-run --locked
            ;;
        msrv)
            version=$(sed -n 's/^rust-version *= *"\([^"]*\)".*/\1/p' Cargo.toml | head -n 1)
            if command -v rustup >/dev/null 2>&1 &&
                rustup toolchain list | grep -q "^$version"; then
                run msrv cargo +"$version" check --lib --locked
            elif [ -n "${CI:-}" ]; then
                echo "FAIL msrv: the Rust $version toolchain is not installed"
                failures="$failures msrv"
            else
                echo "skip msrv (Rust $version toolchain not installed;" \
                    "install it with: rustup toolchain install $version)"
            fi
            ;;
    esac
done

if [ -n "$failures" ]; then
    echo "failed checks:$failures" >&2
    exit 1
fi
