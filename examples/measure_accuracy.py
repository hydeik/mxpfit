"""Tables from the output of measure_accuracy.rs (issue #169).

    python3 examples/measure_accuracy.py DIRECTORY > RESULTS.md

DIRECTORY has steps-<type>.tsv and fits-<type>.tsv.
"""

import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

TYPES = ["f32", "f64", "c32", "c64"]
GROUPS = ["functions", "noise", "close roots", "peaks", "amplitudes", "random sums"]
FACTOR = 5.0


def rows(directory, what):
    out = []
    for t in TYPES:
        path = Path(directory) / f"{what}-{t}.tsv"
        if path.exists():
            with path.open() as f:
                out.extend(csv.DictReader(f, delimiter="\t"))
    return out


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def short(x):
    if math.isnan(x):
        return "-"
    return f"{x:.2f}" if 0.01 <= abs(x) < 1000 else f"{x:.1e}"


def steps(data):
    print("## Every step\n")
    methods = list(dict.fromkeys(r["method"] for r in data))
    titles = {
        "excess": "Largest excess of `||L w||` over the smallest singular value, in `u ||L||`, where that value is at most `0.01 ||L||`",
        "excess, large": "The same where that singular value is above `0.01 ||L||`; the reference"
        " itself is uncertain by about 3 there",
        "values": "Largest error of a singular value, in `u ||L||` (0 for the SVD in double"
        " precision by construction: it is the reference)",
        "loss": "Largest loss of orthogonality `||P^H P - I|| / u`, `P = Q S^-1`",
        "gram": "Largest entry of `Q^H Q - K`, in `u`",
    }
    for quantity, title in titles.items():
        print(f"{title}:\n")
        body = []
        for t in TYPES:
            for m in methods:
                part = [r for r in data if (r["type"], r["method"], r["quantity"]) == (t, m, quantity)]
                if not part:
                    continue
                line = [t, m]
                for g in GROUPS:
                    line.append(short(max((float(r["max"]) for r in part if r["group"] == g), default=math.nan)))
                body.append(line)
        table(["type", "method", *GROUPS], body)
    print("Steps, rebuilds and failed fits:\n")
    body = []
    for t in TYPES:
        for m in methods:
            part = [r for r in data if (r["type"], r["method"], r["quantity"]) == (t, m, "values")]
            if part:
                body.append([t, m] + [sum(int(r[k]) for r in part) for k in ("steps", "rebuilds", "failed")])
    table(["type", "method", "steps", "rebuilds", "failed"], body)
    print("Cases with a loss of orthogonality above `1e3 u`:\n")
    bad = [r for r in data if r["quantity"] == "loss" and float(r["max"]) > 1e3]
    named = [r for r in bad if r["group"] != "random sums"]
    body = [[r["type"], r["case"], r["steps"], r["rebuilds"], r["median"], r["max"]] for r in named]
    for t in TYPES:
        some = [r for r in bad if r["group"] == "random sums" and r["type"] == t]
        if some:
            worst = max(float(r["max"]) for r in some)
            body.append([t, f"{len(some)} of 200 random sums", "", "", "", f"{worst:.3e}"])
    table(["type", "case", "steps", "rebuilds", "median / u", "largest / u"], body)


def fits(data):
    key = ("type", "variant", "group", "case", "eps")
    cells = defaultdict(dict)
    for r in data:
        cells[tuple(r[k] for k in key)][r["method"]] = r
    methods = [m for m in dict.fromkeys(r["method"] for r in data) if m != "svd"]
    print("## Whole fits\n")
    print("Failed fits: " + str(sum(int(r["failed"]) for r in data)) + "\n")
    print(
        "Cells (a case, a variant and an `eps`) whose largest residual / `eps` is more than"
        f" {FACTOR:g} times that of `svd`; in brackets those where it is above 1 as well."
        " `svd-again` is the baseline with other moves, so its count is that of chance.\n"
    )
    exceeding = []
    body = []
    for t in TYPES:
        for m in methods:
            line, seen = [t, m], False
            for random in (False, True):
                count = loud = total = 0
                for k, c in cells.items():
                    if k[0] != t or (k[2] == "random sums") != random or m not in c:
                        continue
                    seen = True
                    total += 1
                    base, value = float(c["svd"]["max"]), float(c[m]["max"])
                    if value > FACTOR * base:
                        count += 1
                        loud += value > 1
                        exceeding.append((value / base, m, k, base, value, c))
                line.append(f"{count} ({loud}) of {total}")
            if seen:
                body.append(line)
    table(["type", "method", "named cases", "random sums"], body)

    print("Largest residual / `eps` over all cells but the random sums, by `eps`; the median of the medians in brackets:\n")
    for t in TYPES:
        for v in ("I", "II"):
            epses = list(dict.fromkeys(k[4] for k in cells if k[0] == t))
            body = []
            for m in ["svd", *methods]:
                line = []
                for e in epses:
                    part = [c[m] for k, c in cells.items() if (k[0], k[1], k[4]) == (t, v, e) and k[2] not in ("random sums", "noise") and m in c]
                    if part:
                        med = sorted(float(r["median"]) for r in part)
                        line.append(f"{short(max(float(r['max']) for r in part))} ({short(med[len(med) // 2])})")
                if line:
                    body.append([m, *line])
            if body:
                print(f"`{t}`, variant {v}, without noise:\n")
                table(["method", *epses], body)

    print("Difference of the median number of terms from `svd`, over all cells: smallest, mean, largest\n")
    body = []
    for t in TYPES:
        for m in methods:
            d = [float(c[m]["terms"]) - float(c["svd"]["terms"]) for k, c in cells.items() if k[0] == t and m in c]
            if d:
                body.append([t, m, f"{min(d):g}", f"{sum(d) / len(d):+.3f}", f"{max(d):g}"])
    table(["type", "method", "smallest", "mean", "largest"], body)

    print(f"Every named cell beyond the factor {FACTOR:g}, and the ten worst random sums of a type and method:\n")
    body = []
    exceeding.sort(key=lambda x: (TYPES.index(x[2][0]), methods.index(x[1]), -x[0]))
    seen = defaultdict(int)
    for factor, m, k, base, value, c in exceeding:
        if k[2] == "random sums":
            seen[k[0], m] += 1
            if seen[k[0], m] > 10:
                continue
        medians = f"{short(float(c['svd']['median']))} / {short(float(c[m]['median']))}"
        body.append([k[0], m, k[1], k[3], k[4], short(base), short(value), short(factor), medians])
    table(["type", "method", "variant", "case", "eps", "svd", "method", "factor", "medians"], body)


if __name__ == "__main__":
    steps(rows(sys.argv[1], "steps"))
    fits(rows(sys.argv[1], "fits"))
