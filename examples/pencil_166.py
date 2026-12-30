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
        for m in ("plain-again", "gs", "hh"):
            line = [t, m]
            for judged in (True, False):
                part = [(k, m, c["plain"], c[m]) for k, c in cells.items() if k[0] == t and (k[4] not in RAISED) == judged]
                over = [x for x in part if beyond(x[3], x[2])]
                line.append(f"{len(over)} of {len(part)}")
                bad[judged] += over
                if judged and m in ("gs", "hh") and t in DOUBLE:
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
    runs = [rows(p) for p in paths]
    gains = {}
    for data in zip(*runs, strict=True):
        r = data[0]
        g = {m: median(float(d["full"]) / float(d[m]) for d in data) for m in ("gs", "hh")}
        gains[tuple(r[k] for k in ("set", "type", "case", "n"))] = g
        print("|", " | ".join([r["set"], r["type"], r["case"], r["n"], r["points"], f"{float(r['full']):.3f}", f"{g['gs']:.3f}", f"{g['hh']:.3f}"]), "|")
    for name in dict.fromkeys(k[0] for k in gains):
        for t in ("f64", "c64", ""):
            part = [g for k, g in gains.items() if k[0] == name and k[1].startswith(t) and int(k[3]) >= 1000]
            if part:
                print(name, t or "both", len(part), {m: round(median(g[m] for g in part), 3) for m in ("gs", "hh")}, "least", {m: round(min(g[m] for g in part), 3) for m in ("gs", "hh")})
    return True


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    cells = None
    if "--cells" in args:
        at = args.index("--cells")
        cells = int(args[at + 1])
        del args[at : at + 2]
    ok = fits(args, cells) if what == "fits" else time(args)
    sys.exit(0 if ok else 1)
