"""Runs examples/audit_86.rs over the variants of #86 (diagnostic branch only).

Usage: audit_86.py PROGRAM OUTPUT.csv

SUMS are taken in double precision one at a time (`+x`), all together (`all`),
and all but one (`all-x`). `ldlt` is the Gramian factorization (cause B),
`roots` the whole computation of the roots from the f32 basis.
"""
import csv, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

SUMS = ["norm", "start", "gs", "fft", "spectral", "horner", "forward", "cg_norm"]
OCTAVE = [round(2 ** (k / 8)) for k in range(136, 145)]
CASES = [
    ("sinc", "1e-4", 1, OCTAVE), ("gauss", "1e-5", 1, OCTAVE), ("gauss", "1e-4", 1, OCTAVE),
    ("noisy", "1e-5", 10, [2**16]), ("noisy", "1e-5", 10, [2**18]),
    ("sinc", "1e-4", 1, [2**20]), ("gauss", "1e-5", 1, [2**20]), ("noisy", "1e-5", 4, [2**20]),
]
ABC = ["norm", "start", "spectral", "ldlt"]
VARIANTS = {"master": [], "ABC": ABC, "all": SUMS + ["ldlt"], "all+roots": SUMS + ["ldlt", "roots"], "f64": None}
VARIANTS |= {"+" + s: [s] for s in SUMS + ["ldlt"]}
VARIANTS |= {"all-" + s: [t for t in SUMS + ["ldlt"] if t != s] for s in SUMS + ["ldlt"]}
VARIANTS |= {"ABC+" + s: ABC + [s] for s in ["gs", "fft", "horner", "forward", "cg_norm", "roots"]}


def run(job):
    variant, (case, eps, trials, sizes) = job
    wide = VARIANTS[variant]
    env = dict(os.environ)
    if wide:
        env["DIAG_WIDE"] = ",".join(wide)
        if "ldlt" in wide:
            env["DIAG_LDLT64"] = "1"
    out = subprocess.run(
        [sys.argv[1], "fast", "f64" if wide is None else "f32", case, eps, str(trials), "0", *map(str, sizes)],
        env=env, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, check=True, timeout=300,
    ).stdout
    rows = [l.split(" ", 10) for l in out.splitlines() if l.startswith("RESULT")]
    assert len(rows) == trials * len(sizes)
    return [[variant, case, eps, *r[5:]] for r in rows]


jobs = [(v, c) for c in reversed(CASES) for v in VARIANTS]
with ThreadPoolExecutor(10) as pool:
    rows = [r for part in pool.map(run, jobs) for r in part]
with open(sys.argv[2], "w", newline="") as f:
    csv.writer(f).writerows([["variant", "case", "eps", "n", "trial", "status", "terms", "error", "path"], *rows])
