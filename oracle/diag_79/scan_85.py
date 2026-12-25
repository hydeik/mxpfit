"""Runs examples/scan_85.rs over all sizes and variants (diagnostic branch only).

Usage: scan_85.py PROGRAM OUTPUT.csv
"""

import csv
import os
import re
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

SIZES = sorted(
    {round(2 ** (k / 2)) for k in range(16, 28)}
    | {round(2 ** (k / 8)) for k in range(112, 145)}
)
CASES = [("sinc", "1e-4", 1), ("gauss", "1e-5", 1), ("gauss", "1e-4", 1), ("noisy", "1e-5", 10)]
VARIANTS = {
    "f32": ("f32", {}),
    "f32+norm": ("f32", {"DIAG_NORM": "1"}),
    "f32+ldlt": ("f32", {"DIAG_LDLT64": "1"}),
    "f32+norm+ldlt": ("f32", {"DIAG_NORM": "1", "DIAG_LDLT64": "1"}),
    "f32+norm+spectral": ("f32", {"DIAG_NORM": "1", "DIAG_SPECTRAL64": "1"}),
    "f32+norm+ldlt+spectral": (
        "f32",
        {"DIAG_NORM": "1", "DIAG_LDLT64": "1", "DIAG_SPECTRAL64": "1"},
    ),
    "f64": ("f64", {}),
}
FIELDS = (
    "variant case eps n trial status terms error error_rounded ms path rank "
    "q_norm_defect kept_outside kept_max d_negative d_nonfinite d_max_over_n iterations"
).split()


def run(job):
    variant, (case, eps, trials), n = job
    scalar, switches = VARIANTS[variant]
    done = subprocess.run(
        [sys.argv[1], scalar, case, eps, str(trials), str(n)],
        env={**os.environ, **switches},
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        check=True,
    )
    rows, seen = [], {}
    for line in done.stdout.splitlines():
        if m := re.search(r"\|q_i\.q_i - 1\| (\S+)", line):
            seen["q_norm_defect"] = m[1]
        elif m := re.search(r"rank (\d+) outside", line):
            seen["rank"] = m[1]
        elif m := re.search(r"kept_outside (\d+) kept_max-1 (\S+)", line):
            seen["kept_outside"], seen["kept_max"] = m[1], m[2]
        elif m := re.search(r"D neg (\d+) nonfinite (\d+) max/N (\S+) cg_iterations (\d+)", line):
            # Of the first solve of a fit; a refit after a miss may follow.
            if "d_negative" not in seen:
                seen.update(
                    d_negative=m[1], d_nonfinite=m[2], d_max_over_n=m[3], iterations=m[4]
                )
        elif line.startswith("RESULT"):
            _, _, _, size, trial, status, terms, error, rounded, ms, path = line.split(" ", 10)
            rows.append(
                dict(
                    variant=variant, case=case, eps=eps, n=size, trial=trial, status=status,
                    terms=terms, error=error, error_rounded=rounded, ms=ms, path=path, **seen,
                )
            )
            seen = {}
    assert len(rows) == trials, (job, done.stdout)
    return rows


jobs = [(v, c, n) for n in reversed(SIZES) for v in VARIANTS for c in CASES]
with ThreadPoolExecutor(8) as pool:
    rows = [row for part in pool.map(run, jobs) for row in part]
rows.sort(key=lambda r: (r["case"], float(r["eps"]), r["variant"], int(r["n"]), int(r["trial"])))
with open(sys.argv[2], "w", newline="") as f:
    writer = csv.DictWriter(f, FIELDS)
    writer.writeheader()
    writer.writerows(rows)
print(len(rows), "fits")
