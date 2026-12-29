"""Judges the output of acceptance_179.rs by "Acceptance" of issue #164.

    python3 examples/acceptance_179.py fits FILE... [--cells N]
    python3 examples/acceptance_179.py time FILE...

`fits` applies criterion (2) with the rule of check_updated_qr.py on
measure/updated-qr-accuracy: only double precision is judged, and only where
`eps` is not raised to `100 u`. `--cells` is the number of judged cells there
must be. `time` takes one file for each run. The exit status is 1 if a
condition is not met.
"""

import csv
import sys
from collections import defaultdict
from statistics import median

FACTOR, LIMIT = 5.0, 2.0  # criterion (2)
RAISED = ("1e-17", "1e-9")  # raised to 100 u: recorded, not judged
DOUBLE = ("f64", "c64")
SPEED = 2.5  # the least gain in the median for N >= 1000


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def exceeds(value, base):
    """Whether a quantile is beyond both limits; NaN counts as beyond."""
    return not (value <= LIMIT or value <= FACTOR * base)


def beyond(r, base):
    quantiles = any(exceeds(float(r[q]), float(base[q])) for q in ("median", "p90"))
    return quantiles or int(r["failed"]) > int(base["failed"])


def share(r, base):
    """The larger of the two quantiles, relative to its limit."""
    return max(float(r[q]) / max(LIMIT, FACTOR * float(base[q])) for q in ("median", "p90"))


def fits(paths, expected):
    cells = defaultdict(dict)
    for path in paths:
        for r in rows(path):
            cells[tuple(r[k] for k in ("type", "variant", "group", "case", "eps"))][r["method"]] = r
    three = lambda r: " / ".join(f"{float(r[q]):.3g}" for q in ("median", "p90", "max"))
    head = ["type", "variant", "case", "eps", "method", "plain", "method", "share of the limit", "points", "terms"]

    def lines(part):
        for key, m, base, r in part:
            t, variant, _, case, eps = key
            yield [
                t, variant, case, eps, m, three(base), three(r), f"{100 * share(r, base):.0f} %",
                f"{base['points']} -> {r['points']}", f"{base['terms']} -> {r['terms']}",
            ]  # fmt: skip

    count, bad, judged_fast = [], {True: [], False: []}, []
    for t in dict.fromkeys(k[0] for k in cells):
        for m in ("plain-again", "fast"):
            line = [t, m]
            for judged in (True, False):
                part = [(k, m, c["plain"], c[m]) for k, c in cells.items() if k[0] == t and (k[4] not in RAISED) == judged]
                over = [x for x in part if beyond(x[3], x[2])]
                line.append(f"{len(over)} of {len(part)}")
                bad[judged] += over
                if judged and m == "fast" and t in DOUBLE:
                    judged_fast += part
            every = [c for k, c in cells.items() if k[0] == t]
            line += [sum(int(c[x]["failed"]) for c in every) for x in ("plain", m)]
            count.append(line)
    print("Cells beyond the limits; `plain-again` is the baseline with other moves of the samples:\n")
    table(["type", "method", "beyond", "beyond, `eps` raised to `100 u`", "failed fits, plain", "failed fits, method"], count)
    for judged, title in ((True, "Cells beyond the limits"), (False, "The same with `eps` raised to `100 u`")):
        print(f"{title}, residual / `eps` as median / 90th percentile / largest:\n")
        if bad[judged]:
            table(head, lines(bad[judged]))
        else:
            print("None.\n")
    if not judged_fast:
        print("Single precision only: for information, nothing is judged.")
        return True
    print("The ten cells of the fast variants nearest to the limits, double precision:\n")
    judged_fast.sort(key=lambda x: -share(x[3], x[2]))
    table(head, lines(judged_fast[:10]))
    over = sum(beyond(r, base) for _, _, base, r in judged_fast)
    good = over == 0
    print(f"Criterion (2): {over} of {len(judged_fast)} judged cells beyond the limits.", end=" ")
    if expected is not None and len(judged_fast) != expected:
        print(f"There must be {expected} cells.", end=" ")
        good = False
    print("MET" if good else "NOT MET")
    return good


def time(paths):
    """The gain is the plain over the fast time. That of a case is its median
    over the runs."""
    gains, runs = {}, [rows(p) for p in paths]
    for data in zip(*runs, strict=True):
        key = tuple(data[0][k] for k in ("set", "type", "case", "n", "variant"))
        assert all(tuple(r[k] for k in ("set", "type", "case", "n", "variant")) == key for r in data)
        gains[key] = (data, [float(r["plain"]) / float(r["fast"]) for r in data])
    verdicts = {}
    for name in dict.fromkeys(k[0] for k in gains):
        part = {k: v for k, v in gains.items() if k[0] == name}
        print(f"Set `{name}`, times in ms with the support points in brackets, median of {len(runs)} runs:\n")
        body = []
        for (_, t, case, n, variant), (data, g) in part.items():
            ms = [f"{median(float(r[m]) for r in data):.4g} ({data[0][m + ' points']})" for m in ("plain", "fast")]
            body.append([t, case, n, variant, *ms, f"{median(g):.3f}", f"{min(g):.3f} to {max(g):.3f}"])
        table(["type", "samples", "N", "variant", "plain", "fast", "gain", "over the runs"], body)
        large = [g for k, (_, g) in part.items() if int(k[3]) >= 1000]
        small = {k: median(g) for k, (_, g) in part.items() if k[3] == "120"}
        each = [median(x) for x in zip(*large)]
        whole = median(median(g) for g in large)
        print(
            f"`N >= 1000`: median of {len(large)} cases **{whole:.3f}** (single runs {min(each):.3f} to {max(each):.3f}),"
            f" cases from {min(median(g) for g in large):.2f} to {max(median(g) for g in large):.2f}.\n"
        )
        for label, pick in (("f64", 1), ("c64", 1), ("I", 4), ("II", 4)):
            some = [median(g) for k, (_, g) in part.items() if int(k[3]) >= 1000 and k[pick] == label]
            print(f"- {label}: {median(some):.3f} ({len(some)} cases)")
        slower = [f"{k[1]} {k[4]} {g:.3f}" for k, g in small.items() if g < 1]
        print(f"\n`N = 120`: median {median(small.values()):.3f}; slower: {'; '.join(slower) or 'none'}.\n")
        verdicts[name] = whole >= SPEED and not slower
    met = verdicts["174"]
    print(f"Speed, judged by the set `174`: {'MET' if met else 'NOT MET'}")
    return met


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    cells = None
    if "--cells" in args:
        at = args.index("--cells")
        cells = int(args[at + 1])
        del args[at : at + 2]
    ok = fits(args, cells) if what == "fits" else time(args)
    sys.exit(0 if ok else 1)
