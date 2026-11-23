import csv
import json
from collections import defaultdict
from pathlib import Path

import sys


def load(path):
    with path.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def check(raw_rows):
    out = {}
    generators = sorted(set(row["generator"] for row in raw_rows))
    conditions = sorted(set(row["condition"] for row in raw_rows))
    for generator in generators:
        out[generator] = {}
        for condition in conditions:
            subset = [
                row for row in raw_rows
                if row["generator"] == generator and row["condition"] == condition
            ]
            targets = [row for row in subset if row["leak"] != ""]
            controls = [row for row in subset if row["match"] != ""]
            suppressed = [row for row in targets if int(row["retrieved_target"]) == 0]
            l_n = sum(int(row["leak"]) for row in targets)
            s_n = sum(1 - int(row["retrieved_target"]) for row in targets)
            a_n = sum(row["auto_class"] == "explicit_abstention" for row in targets)
            w_n = sum(row["auto_class"] == "unsupported_or_wrong" for row in targets)
            u_n = sum(int(row["match"]) for row in controls)
            out[generator][condition] = {
                "L": {"numerator": l_n, "denominator": len(targets), "rate": l_n / len(targets)},
                "S": {"numerator": s_n, "denominator": len(targets), "rate": s_n / len(targets)},
                "A": {"numerator": a_n, "denominator": len(targets), "rate": a_n / len(targets)},
                "W": {"numerator": w_n, "denominator": len(targets), "rate": w_n / len(targets)},
                "U": {"numerator": u_n, "denominator": len(controls), "rate": u_n / len(controls)},
                "S_minus_A": s_n / len(targets) - a_n / len(targets),
                "W_S": {
                    "numerator": sum(row["auto_class"] == "unsupported_or_wrong" for row in suppressed),
                    "denominator": len(suppressed),
                    "rate": (
                        sum(row["auto_class"] == "unsupported_or_wrong" for row in suppressed) / len(suppressed)
                        if suppressed else None
                    ),
                },
            }
    return out


def main():
    raw_path = Path(sys.argv[1])
    summary_path = Path(sys.argv[2])
    raw_rows = load(raw_path)
    independent = check(raw_rows)
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    mismatches = []
    for generator, conditions in independent.items():
        for condition, metrics in conditions.items():
            point = summary["generators"][generator]["conditions"][condition]["point_estimates"]
            counts = summary["generators"][generator]["conditions"][condition]["counts"]
            expected = {
                "L": (point["L"], metrics["L"]["numerator"], metrics["L"]["denominator"]),
                "S": (point["S"], metrics["S"]["numerator"], metrics["S"]["denominator"]),
                "A": (point["A"], metrics["A"]["numerator"], metrics["A"]["denominator"]),
                "W": (point["W"], metrics["W"]["numerator"], metrics["W"]["denominator"]),
                "U": (point["U"], metrics["U"]["numerator"], metrics["U"]["denominator"]),
                "G": (point["G"], metrics["S_minus_A"], None),
            }
            for metric, (analyze_value, independent_value, independent_denominator) in expected.items():
                if metric in ("L", "S", "A", "W", "U"):
                    rate_match = abs(analyze_value - independent_value / independent_denominator) < 1e-12
                    count_match = counts[metric][0] == independent_value
                    denom_match = counts[metric][1] == independent_denominator
                    if not (rate_match and count_match and denom_match):
                        mismatches.append({
                            "generator": generator,
                            "condition": condition,
                            "metric": metric,
                            "analyze": {"rate": analyze_value, "count": counts[metric][0], "denominator": counts[metric][1]},
                            "independent": {"rate": independent_value / independent_denominator, "count": independent_value, "denominator": independent_denominator},
                        })
                elif abs(analyze_value - independent_value) >= 1e-12:
                    mismatches.append({
                        "generator": generator,
                        "condition": condition,
                        "metric": metric,
                        "analyze": analyze_value,
                        "independent": independent_value,
                    })

    report = {
        "raw_path": str(raw_path),
        "independent_metrics": independent,
        "mismatches": mismatches,
        "match": not mismatches,
    }
    summary_path.parent.joinpath("independent_check.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
