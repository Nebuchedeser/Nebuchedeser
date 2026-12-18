"""Optional calculation for the report. Use the counts in metrics.json."""

import json
import math
from pathlib import Path


def interval(hits, n):
    p = hits / n
    z = 1.959963984540054
    scale = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / scale
    radius = z * math.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / scale
    return max(0, center - radius), min(1, center + radius)


def show(name, result):
    hits, n = result["hits"], result["n"]
    low, high = interval(hits, n)
    print(f"{name:20} {hits}/{n}  {hits/n:.1%}   95% interval {low:.1%} to {high:.1%}")


if __name__ == "__main__":
    data = json.loads(Path(__file__).with_name("metrics.json").read_text())
    for method, results in data["methods"].items():
        print("\n" + method)
        for fault, counts in results["by_class"].items():
            show(fault, counts["correct_type"])
        show("Targets flagged", results["target_reject"])
        show("Exact fault set", results["exact_target_set"])
        show("Normal false alarms", results["normal_false_alarm"])
        show("Other faults flagged", results["other_anomaly_flag"])
