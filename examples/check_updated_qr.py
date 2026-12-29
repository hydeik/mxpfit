"""Judges the output of measure_accuracy.rs by the criterion of #172 (issue #175).

    python3 examples/check_updated_qr.py DIRECTORY > RESULTS.md

DIRECTORY has steps-<type>.tsv and fits-<type>.tsv, or fits of selected cases
under any other name that starts with "fits-".
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

TYPES = ["f32", "f64", "c32", "c64"]
EXCESS = 10.0  # criterion (1), in u ||L||
FACTOR, LIMIT = 5.0, 2.0  # criterion (2)
BREAKDOWN = 1e4  # a loss of orthogonality, in u
RAISED = ("1e-17", "1e-9")  # raised to 100 u: recorded, not judged


def rows(directory, what):
    out = []
    for path in sorted(Path(directory).glob(f"{what}-*.tsv")):
        with path.open() as f:
            out.extend(csv.DictReader(f, delimiter="\t"))
    return out


def table(head, body):
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for line in body:
        print("| " + " | ".join(str(x) for x in line) + " |")
    print()


def steps(data):
    if not data:
        return
    print("## Criterion (1) and the orthogonality, over all steps\n")
    print(
        "Largest excess in `u ||L||`, where the smallest singular value is at most `0.01 ||L||`"
        " (small) and above it (large; the reference is uncertain by about 3 there), largest"
        f" error of a singular value in `u ||L||`, largest loss of orthogonality in `u`, and"
        f" the cases with a loss above `{BREAKDOWN:g} u`.\n"
    )
    body = []
    for t in TYPES:
        for m in dict.fromkeys(r["method"] for r in data):
            part = [r for r in data if (r["type"], r["method"]) == (t, m)]
            if not part:
                continue

            def largest(quantity):
                x = [float(r["max"]) for r in part if r["quantity"] == quantity]
                return f"{max(x):.3g}" if x else "-"

            each = [r for r in part if r["quantity"] == "values"]
            total = [sum(int(r[k]) for r in each) for k in ("steps", "rebuilds", "failed")]
            bad = [r["case"] for r in part if r["quantity"] == "loss" and not float(r["max"]) <= BREAKDOWN]
            excess = [largest("excess"), largest("excess, large")]
            meets = "yes" if max(float(x) for x in excess if x != "-") <= EXCESS else "**no**"
            lost = "; ".join(bad[:4]) + (f"; {len(bad) - 4} more" if len(bad) > 4 else "") or "none"
            body.append([t, m, *total, *excess, meets, largest("values"), largest("loss"), lost])
    table(
        ["type", "method", "steps", "rebuilds", "failed", "small", "large", "meets (1)", "values", "loss", "broken down"],
        body,
    )


def exceeds(value, base):
    """Whether a quantile is beyond both limits; NaN counts as beyond."""
    return not (value <= LIMIT or value <= FACTOR * base)


def fits(data):
    if not data:
        return
    cells = defaultdict(dict)
    for r in data:
        cells[tuple(r[k] for k in ("type", "variant", "group", "case", "eps"))][r["method"]] = r
    methods = [m for m in dict.fromkeys(r["method"] for r in data) if m != "svd"]
    print("## Criterion (2), whole fits\n")
    print(
        "Cells (a case, a variant and an `eps`) whose median or 90th percentile of the residual /"
        f" `eps` is above {FACTOR:g} times that of `svd` and above {LIMIT:g}. `svd-again` is the"
        " baseline with other moves of the samples, so its count is that of chance.\n"
    )
    body, beyond = [], []
    for t in TYPES:
        for m in methods:
            count = {True: [0, 0], False: [0, 0]}
            failed = 0
            for key, cell in cells.items():
                if key[0] != t or m not in cell:
                    continue
                base, r = cell["svd"], cell[m]
                judged = key[4] not in RAISED
                failed += int(r["failed"])
                count[judged][1] += 1
                if any(exceeds(float(r[q]), float(base[q])) for q in ("median", "p90")) or int(r["failed"]) > int(base["failed"]):
                    count[judged][0] += 1
                    beyond.append((not judged, TYPES.index(t), key, m, base, r))
            if count[True][1] + count[False][1]:
                line = [f"{a} of {b}" for a, b in (count[True], count[False])]
                body.append([t, m, *line, failed])
    table(["type", "method", "beyond, judged", "beyond, `eps` raised to `100 u`", "failed fits"], body)
    three = lambda r: " / ".join(f"{float(r[q]):.3g}" for q in ("median", "p90", "max"))
    head = ["type", "variant", "case", "eps", "method", "svd", "method", "points", "terms"]
    beyond.sort(key=lambda x: x[:4])
    for raised, title in ((False, "Judged cells beyond the limits"), (True, "The same with `eps` raised to `100 u`")):
        part = [x for x in beyond if x[0] == raised]
        print(f"{title}, as median / 90th percentile / largest:\n")
        lines = [
            [k[0], k[1], k[3], k[4], m, three(b), three(r), f"{b['points']} -> {r['points']}", f"{b['terms']} -> {r['terms']}"]
            for _, _, k, m, b, r in part
        ]
        if lines:
            table(head, lines)
        else:
            print("None.\n")


if __name__ == "__main__":
    steps(rows(sys.argv[1], "steps"))
    fits(rows(sys.argv[1], "fits"))
