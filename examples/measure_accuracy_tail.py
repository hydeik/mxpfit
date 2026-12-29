"""The table of the repeated cells of measure_accuracy.rs (issue #169).

    python3 examples/measure_accuracy_tail.py DIRECTORY

Residual / eps as median / 90th percentile / largest, and the largest relative
to that of `svd`.
"""

import csv
import sys
from pathlib import Path

METHODS = ["svd", "svd-again", "fresh", "updated", "updated+cache", "svd/roots64"]


def three(r):
    return " / ".join(f"{float(r[q]):.3g}" for q in ("median", "p90", "max"))


print("| type | variant | case | eps | " + " | ".join(METHODS) + " |")
print("|" + "---|" * (4 + len(METHODS)))
for path in sorted(Path(sys.argv[1]).glob("*.tsv")):
    cells = {}
    with path.open() as f:
        for r in csv.DictReader(f, delimiter="\t"):
            cells.setdefault((r["type"], r["variant"], r["case"], r["eps"]), {})[r["method"]] = r
    for key, cell in cells.items():
        base = float(cell["svd"]["max"])
        line = list(key)
        for m in METHODS:
            r = cell.get(m)
            factor = "" if r is None or m == "svd" else f" (x{float(r['max']) / base:.2g})"
            line.append("-" if r is None else three(r) + factor)
        print("| " + " | ".join(line) + " |")
