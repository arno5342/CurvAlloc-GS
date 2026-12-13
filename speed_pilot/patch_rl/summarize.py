"""Validate archived DTU scores or summarize two complete output directories."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import fmean

SCANS = (24, 37, 40, 55, 63, 65, 69, 83, 97, 105, 106, 110, 114, 118, 122)
METRICS = ("mean_d2s", "mean_s2d", "overall")
HEADER = "scan,d2s1,s2d1,overall1,d2s2,s2d2,overall2,selected_run,best_d2s,best_s2d,best_overall".split(
    ","
)


def pair(scan, a, b):
    for x, y, z in (a, b):
        if (
            not all(math.isfinite(v) and v >= 0 for v in (x, y, z))
            or abs((x + y) / 2 - z) > 1e-9
        ):
            raise ValueError(f"Invalid metrics for scan{scan}")
    run = 1 if a[2] <= b[2] else 2
    return [scan, *a, *b, run, *(a if run == 1 else b)]


def table(rows):
    if tuple(row[0] for row in rows) != SCANS:
        raise ValueError("Expected all 15 DTU scenes in ascending order")
    return [
        HEADER,
        *rows,
        [
            "Mean(15)",
            *["" if i == 7 else fmean(r[i] for r in rows) for i in range(1, 11)],
        ],
    ]


def read(root, scan, run):
    path = (
        root
        / f"run{run}"
        / f"scan{scan}"
        / "mesh_40000"
        / "raw"
        / f"scan{scan}"
        / "results.json"
    )
    result = json.loads(path.read_text())
    return [float(result[k]) for k in METRICS]


if __name__ == "__main__":
    if len(sys.argv) == 1:
        with (Path(__file__).parent / "results/paired.csv").open(newline="") as file:
            saved = list(csv.reader(file))
        data = table(
            [
                pair(int(r[0]), list(map(float, r[1:4])), list(map(float, r[4:7])))
                for r in saved[1:-1]
            ]
        )
        for expected, actual in zip(data, saved):
            if len(actual) != len(expected) or any(
                str(x) != y
                if isinstance(x, str)
                else not math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-12)
                for x, y in zip(expected, actual)
            ):
                raise ValueError(f"Inconsistent row {actual}")
    else:
        root = Path(sys.argv[1])
        data = table(
            [pair(scan, read(root, scan, 1), read(root, scan, 2)) for scan in SCANS]
        )
    csv.writer(sys.stdout, lineterminator="\n").writerows(data)
