"""Judges the output of acceptance_166 by "Acceptance" of issue #166.

    python3 judge.py fits FILE... [--cells N]
    python3 judge.py time FILE...

`fits`: the median and the 90th percentile of the residual / `eps` are each at
most 5 times those of master, or at most 2. Judged are the cells in double
precision whose `eps` is not raised to `100 u`. `--cells` is the number of
judged cells there must be. `time` takes one file for each run. The exit status
is 1 if a condition is not met.
"""

import csv
import sys
from statistics import median

FACTOR, LIMIT = 5.0, 2.0
RAISED = {"f64": "1e-17", "c64": "1e-17", "f32": "1e-9", "c32": "1e-9"}
GAIN = 1.25  # for N >= 1000, in the median of the set 174
QUANTILES = ("median", "p90")


def rows(path):
    with open(path) as f:
        return list(csv.DictReader(f, delimiter="\t"))


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def beyond(r, base):
    """Whether a quantile is beyond both limits; NaN counts as beyond."""
    pairs = ((float(r[q]), float(base[q])) for q in QUANTILES)
    return any(not (x <= LIMIT or x <= FACTOR * b) for x, b in pairs)


def share(r, base):
    """The larger of the two quantiles, relative to its limit."""
    return max(float(r[q]) / max(LIMIT, FACTOR * float(base[q])) for q in QUANTILES)


def growth(r, base):
    """The larger of the two ratios to master."""
    return max(float(r[q]) / float(base[q]) if float(base[q]) else 0.0 for q in QUANTILES)


def between(r):
    """Whether at least half of the fits have 3 m <= N < 4 m."""
    return 2 * int(r["between"]) >= int(r["trials"])


def fits(paths, expected):
    cells = {}
    for path in paths:
        for r in rows(path):
            key = tuple(r[k] for k in ("type", "group", "case", "n", "eps"))
            cells.setdefault(key, {})[r["method"]] = r
    raised = lambda k: RAISED[k[0]] == k[4]
    few = lambda k: k[1] == "few samples"
    kinds = [
        ("cases of the prototype", lambda k, c: not raised(k) and not few(k)),
        ("group `few samples`", lambda k, c: not raised(k) and few(k)),
        ("both, `3 m <= N < 4 m` in at least half of the fits", lambda k, c: not raised(k) and between(c["new"])),
        ("both, `3 m <= N < 4 m` in some fit", lambda k, c: not raised(k) and int(c["new"]["between"]) > 0),
        ("both, not reduced in any fit", lambda k, c: not raised(k) and c["new"]["full"] == c["new"]["trials"]),
        ("`eps` raised to `100 u`, not judged", lambda k, c: raised(k)),
    ]  # fmt: skip
    body = []
    for t in dict.fromkeys(k[0] for k in cells):
        for name, chosen in kinds:
            part = [c for k, c in cells.items() if k[0] == t and chosen(k, c)]
            line = [t, name, len(part)]
            line += [sum(beyond(c[m], c["master"]) for c in part) for m in ("new", "master-again")]
            line += [sum(int(c[m]["failed"]) for c in part) for m in ("master", "new")]
            trials = sum(int(c["new"]["trials"]) for c in part)
            line.append(f"{sum(int(c['new']['other_points']) for c in part)} of {trials}")
            line.append(sum(int(c["new"]["between"]) for c in part))
            body.append(line)
    print("Cells beyond the limits. `master-again` is master with other moves of the samples.\n")
    table(["type", "cells", "number", "beyond, new", "beyond, master-again", "failed fits, master", "failed fits, new",
           "fits with another number of points", "fits with `3 m <= N < 4 m`"], body)  # fmt: skip

    three = lambda r: " / ".join(f"{float(r[q]):.3g}" for q in (*QUANTILES, "max"))
    head = ["type", "case", "N", "eps", "master", "new", "master-again", "share of the limit", "ratio", "points", "terms"]

    def lines(part):
        for k, c in part:
            m, r = c["master"], c["new"]
            yield [k[0], k[2], k[3], k[4], three(m), three(r), three(c["master-again"]), f"{100 * share(r, m):.0f} %",
                   f"{growth(r, m):.2f}", f"{m['points']} -> {r['points']}", f"{m['terms']} -> {r['terms']}"]  # fmt: skip

    def show(title, part):
        print(f"{title}, residual / `eps` as median / 90th percentile / largest:\n")
        if part:
            table(head, lines(part))
        else:
            print("None.\n")

    judged = [(k, c) for k, c in cells.items() if not raised(k)]
    over = [(k, c) for k, c in judged if beyond(c["new"], c["master"])]
    show("Cells beyond the limits", over)
    show("The same with `eps` raised to `100 u`, not judged",
         [(k, c) for k, c in cells.items() if raised(k) and beyond(c["new"], c["master"])])  # fmt: skip
    judged.sort(key=lambda x: -share(x[1]["new"], x[1]["master"]))
    show("The ten cells nearest to the limits", judged[:10])
    show("The five nearest to the limits with `3 m <= N < 4 m`", [x for x in judged if between(x[1]["new"])][:5])
    judged.sort(key=lambda x: -growth(x[1]["new"], x[1]["master"]))
    show("The five with the largest ratio of a quantile to that of master", judged[:5])
    ratios = [float(c["new"][q]) / float(c["master"][q]) for _, c in judged for q in QUANTILES if float(c["master"][q])]
    print(f"Median of the ratios of all quantiles: {median(ratios):.3f}.\n")

    if not all(k[0] in ("f64", "c64") for k in cells):
        print("Single precision: for information, nothing is judged.")
        return True
    good = not over
    print(f"Accuracy: {len(over)} of {len(judged)} judged cells beyond the limits.", end=" ")
    if expected is not None and len(judged) != expected:
        print(f"There must be {expected} cells.", end=" ")
        good = False
    print("MET" if good else "NOT MET")
    return good


def time(paths):
    runs = [rows(p) for p in paths]
    gain = lambda r, m: float(r["master"]) / float(r[m])
    cases = {}
    for data in zip(*runs, strict=True):
        r = data[0]
        cases[tuple(r[k] for k in ("set", "type", "case", "n"))] = data
    spread = lambda x: f"{median(x):.3f} ({min(x):.3f} to {max(x):.3f})"
    print(f"Medians of {len(runs)} runs, smallest and largest run in brackets. `master / master` is the same for two solvers of master.\n")
    table(["set", "type", "case", "N", "points", "master, ms", "new, ms", "gain", "master / master"],
          [[*k, f"{d[0]['points']} -> {d[0]['points_new']}", *(f"{median(float(r[m]) for r in d):.4f}" for m in ("master", "new")),
            spread([gain(r, "new") for r in d]), spread([gain(r, "again") for r in d])] for k, d in cases.items()])  # fmt: skip

    def overall(name, t, m):
        """The median over the cases: of the medians of the runs, and in each run."""
        part = [d for k, d in cases.items() if k[0] == name and t in ("both", k[1]) and int(k[3]) >= 1000]
        of_runs = [median(gain(d[i], m) for d in part) for i in range(len(runs))]
        value = median(median(gain(r, m) for r in d) for d in part)
        least = min(median(gain(r, m) for r in d) for d in part)
        return value, [name, t, len(part), f"{value:.3f}", f"{min(of_runs):.3f} to {max(of_runs):.3f}", f"{least:.3f}"]

    print("Gain for `N >= 1000`:\n")
    table(["set", "type", "cases", "median", "median of the cases in a single run", "smallest case"],
          [overall(s, t, "new")[1] for s in dict.fromkeys(k[0] for k in cases) for t in ("f64", "c64", "both")])  # fmt: skip
    value = overall("174", "both", "new")[0]
    small = [median(gain(r, "new") for r in d) for k, d in cases.items() if k[0] == "174" and k[3] == "120"]
    first, second = value >= GAIN, min(small) >= 1.0
    print(f"Speed, N >= 1000: {value:.3f}, at least {GAIN} needed.", "MET" if first else "NOT MET")
    print(f"\nSpeed, N = 120: {', '.join(f'{x:.3f}' for x in small)}, at least 1 needed.", "MET" if second else "NOT MET")
    return first and second


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    cells = None
    if "--cells" in args:
        at = args.index("--cells")
        cells = int(args[at + 1])
        del args[at : at + 2]
    sys.exit(0 if (fits(args, cells) if what == "fits" else time(args)) else 1)
