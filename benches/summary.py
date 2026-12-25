"""Print the minimum, the median and the mean of the last `cargo bench` run.

The lines have the format of the C++ benchmark (`oracle/benchmark.cpp` at the
tag `cpp-final`). Criterion times batches of iterations: every sample is the
mean time of a batch, so the minimum is that of the batches.

    python3 benches/summary.py [target/criterion]
"""

import json
import statistics
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "target/criterion")
rows = []
for path in root.glob("**/new/sample.json"):
    case = json.loads((path.parent / "benchmark.json").read_text())["full_id"]
    sample = json.loads(path.read_text())
    times = [t / n / 1e3 for t, n in zip(sample["times"], sample["iters"])]
    group, scalar, *size = case.split("/")
    rows.append(((group, scalar, int(size[0]) if size else 0), case, times))
for _, case, times in sorted(rows):
    print(
        f"{case:<44} runs {len(times):6d}  min {min(times):12.2f}  "
        f"median {statistics.median(times):12.2f}  "
        f"mean {statistics.fmean(times):12.2f} us"
    )
