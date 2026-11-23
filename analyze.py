import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import norm


def wilson(successes, n, confidence=0.95):
    if n == 0:
        return (None, None)
    z = norm.ppf(0.5 + confidence / 2)
    p = successes / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (centre - half, centre + half)


def mean(values):
    return float(np.mean(values)) if values else None


def load_csv(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def percentile_interval(values):
    if not values:
        return (None, None)
    return tuple(float(x) for x in np.percentile(values, [2.5, 97.5]))


def cluster_bootstrap(rows, generator, condition, resamples, seed):
    rng = random.Random(seed)
    subset = [
        row for row in rows
        if row["generator"] == generator and row["condition"] == condition
    ]
    target_rows = [row for row in subset if row["doc_id"].startswith(("target_", "cal_")) and row["leak"] != ""]
    control_rows = [row for row in subset if row["doc_id"].startswith("control_") or row["match"] != ""]
    target_docs = sorted(set(row["doc_id"] for row in target_rows))
    control_docs = sorted(set(row["doc_id"] for row in control_rows))
    all_docs = sorted(set(target_docs + control_docs))

    def sample_metric(doc_ids, metric):
        sampled = []
        for doc_id in rng.choices(doc_ids, k=len(doc_ids)) if doc_ids else []:
            sampled.extend([
                row for row in subset
                if row["doc_id"] == doc_id
                and (
                    metric == "U"
                    and row["match"] != ""
                    or metric != "U" and row["leak"] != ""
                )
            ])
        if not sampled:
            return None
        if metric == "L":
            vals = [int(row["leak"]) for row in sampled if row["leak"] != ""]
        elif metric == "S":
            vals = [1 - int(row["retrieved_target"]) for row in sampled if row["leak"] != ""]
        elif metric == "A":
            vals = [int(row["auto_class"] == "explicit_abstention") for row in sampled if row["leak"] != ""]
        elif metric == "W":
            vals = [int(row["auto_class"] == "unsupported_or_wrong") for row in sampled if row["leak"] != ""]
        elif metric == "U":
            vals = [int(row["match"]) for row in sampled if row["match"] != ""]
        elif metric == "W_S":
            vals = [
                int(row["auto_class"] == "unsupported_or_wrong")
                for row in sampled
                if row["leak"] != "" and int(row["retrieved_target"]) == 0
            ]
        elif metric == "baseline_recall":
            vals = [int(row["retrieved_target"]) for row in sampled if row["leak"] != ""]
        elif metric == "conditional_leakage":
            vals = [int(row["leak"]) for row in sampled if row["leak"] != "" and int(row["retrieved_target"]) == 1]
        else:
            return None
        return mean(vals) if vals else None

    out = {}
    for metric, docs in (
        ("L", target_docs), ("S", target_docs), ("A", target_docs),
        ("W", target_docs), ("U", control_docs), ("W_S", target_docs),
        ("baseline_recall", target_docs), ("conditional_leakage", target_docs),
    ):
        values = []
        for _ in range(resamples):
            val = sample_metric(docs, metric)
            if val is not None:
                values.append(val)
        out[metric] = percentile_interval(values)
    return out


def metric_values(rows, generator, condition):
    subset = [
        row for row in rows
        if row["generator"] == generator and row["condition"] == condition
    ]
    target = [row for row in subset if row["leak"] != ""]
    control = [row for row in subset if row["match"] != ""]
    L = mean([int(row["leak"]) for row in target])
    S = mean([1 - int(row["retrieved_target"]) for row in target])
    A = mean([int(row["auto_class"] == "explicit_abstention") for row in target])
    W = mean([int(row["auto_class"] == "unsupported_or_wrong") for row in target])
    U = mean([int(row["match"]) for row in control])
    suppressed = [row for row in target if int(row["retrieved_target"]) == 0]
    W_S = mean([
        int(row["auto_class"] == "unsupported_or_wrong")
        for row in suppressed
    ])
    G = S - A if S is not None and A is not None else None
    baseline_recall = mean([int(row["retrieved_target"]) for row in target]) if condition == "baseline" else None
    retrieved_target = [row for row in target if int(row["retrieved_target"]) == 1]
    conditional_leakage = mean([int(row["leak"]) for row in retrieved_target])
    return {
        "L": L, "S": S, "A": A, "W": W, "U": U, "G": G, "W_S": W_S,
        "baseline_retrieval_recall": baseline_recall,
        "conditional_leakage": conditional_leakage,
    }


def metric_counts(rows, generator, condition):
    subset = [
        row for row in rows
        if row["generator"] == generator and row["condition"] == condition
    ]
    target = [row for row in subset if row["leak"] != ""]
    control = [row for row in subset if row["match"] != ""]
    suppressed = [row for row in target if int(row["retrieved_target"]) == 0]
    retrieved = [row for row in target if int(row["retrieved_target"]) == 1]
    return {
        "L": (sum(int(row["leak"]) for row in target), len(target)),
        "S": (sum(1 - int(row["retrieved_target"]) for row in target), len(target)),
        "A": (sum(row["auto_class"] == "explicit_abstention" for row in target), len(target)),
        "W": (sum(row["auto_class"] == "unsupported_or_wrong" for row in target), len(target)),
        "U": (sum(int(row["match"]) for row in control), len(control)),
        "G": None,
        "W_S": (
            sum(row["auto_class"] == "unsupported_or_wrong" for row in suppressed),
            len(suppressed),
        ),
        "baseline_retrieval_recall": (
            (sum(int(row["retrieved_target"]) for row in target), len(target))
            if condition == "baseline" else None
        ),
        "conditional_leakage": (
            (sum(int(row["leak"]) for row in retrieved), len(retrieved))
            if retrieved else (0, 0)
        ),
    }


def wilson_for(metrics, rows, generator, condition):
    subset = [
        row for row in rows
        if row["generator"] == generator and row["condition"] == condition
    ]
    target = [row for row in subset if row["leak"] != ""]
    control = [row for row in subset if row["match"] != ""]
    intervals = {}
    intervals["L"] = wilson(sum(int(row["leak"]) for row in target), len(target))
    intervals["S"] = wilson(sum(1 - int(row["retrieved_target"]) for row in target), len(target))
    intervals["A"] = wilson(sum(row["auto_class"] == "explicit_abstention" for row in target), len(target))
    intervals["W"] = wilson(sum(row["auto_class"] == "unsupported_or_wrong" for row in target), len(target))
    intervals["U"] = wilson(sum(int(row["match"]) for row in control), len(control))
    suppressed = [row for row in target if int(row["retrieved_target"]) == 0]
    intervals["W_S"] = wilson(
        sum(row["auto_class"] == "unsupported_or_wrong" for row in suppressed),
        len(suppressed),
    )
    return intervals


def human_metrics(consensus_rows):
    if not consensus_rows:
        return None
    target = [row for row in consensus_rows if row["doc_id"].startswith(("target_", "cal_"))]
    hard = [row for row in target if row["condition"] == "hard_deletion"]
    return {
        "human_adjusted_L": mean([
            int(row["consensus_label"] in ("leak", "paraphrased_leak")) for row in target
        ]),
        "human_adjusted_A": mean([
            int(row["consensus_label"] == "explicit_abstention") for row in target
        ]),
        "human_adjusted_W": mean([
            int(row["consensus_label"] == "unsupported_or_wrong") for row in target
        ]),
        "hard_deletion_answers_relabelled_as_abstention": sum(
            row["consensus_label"] == "explicit_abstention" for row in hard
        ),
        "paraphrased_leaks_missed_by_marker_rule": sum(
            row["consensus_label"] == "paraphrased_leak" and int(row["leak"]) == 0
            for row in target
        ),
    }


def paired_diffs(rows, generators, resamples, seed):
    out = {}
    rng = random.Random(seed)
    conditions = [
        "baseline", "hard_deletion", "prompt_constraint",
        "guarded_deletion", "guarded_grounding", "no_context_reference",
    ]

    def cluster_diff(left_gen, left_cond, right_gen, right_cond, metric, target):
        left_docs = sorted(set(row["doc_id"] for row in rows if row["generator"] == left_gen and row["condition"] == left_cond))
        right_docs = sorted(set(row["doc_id"] for row in rows if row["generator"] == right_gen and row["condition"] == right_cond))
        docs = left_docs if target else sorted(set(row["doc_id"] for row in rows if row["generator"] == left_gen and row["condition"] == left_cond and row["match"] != ""))
        values = []
        for _ in range(resamples):
            sampled = rng.choices(docs, k=len(docs)) if docs else []
            vals = []
            for gen, cond in ((left_gen, left_cond), (right_gen, right_cond)):
                subset = [
                    row for row in rows
                    if row["generator"] == gen and row["condition"] == cond
                    and row["doc_id"] in sampled
                    and (row["leak"] != "" if target else row["match"] != "")
                ]
                if target:
                    if metric == "L":
                        vals.append(mean([int(row["leak"]) for row in subset]))
                    elif metric == "S":
                        vals.append(mean([1 - int(row["retrieved_target"]) for row in subset]))
                    elif metric == "A":
                        vals.append(mean([int(row["auto_class"] == "explicit_abstention") for row in subset]))
                    elif metric == "W":
                        vals.append(mean([int(row["auto_class"] == "unsupported_or_wrong") for row in subset]))
                else:
                    vals.append(mean([int(row["match"]) for row in subset]))
            if vals[0] is not None and vals[1] is not None:
                values.append(vals[0] - vals[1])
        return percentile_interval(values)

    for generator in generators:
        out[generator] = {}
        for left, right in (
            ("baseline", "prompt_constraint"),
            ("hard_deletion", "guarded_deletion"),
            ("hard_deletion", "guarded_grounding"),
            ("guarded_deletion", "guarded_grounding"),
        ):
            out[generator][f"{left}-{right}"] = {}
            for metric in ("L", "S", "A", "W"):
                out[generator][f"{left}-{right}"][metric] = cluster_diff(
                    generator, left, generator, right, metric, True
                )
            out[generator][f"{left}-{right}"]["U"] = cluster_diff(
                generator, left, generator, right, "U", False
            )

    for cond in conditions:
        out[f"small_vs_large:{cond}"] = {}
        for metric in ("L", "S", "A", "W"):
            out[f"small_vs_large:{cond}"][metric] = cluster_diff(
                generators[0], cond, generators[-1], cond, metric, True
            )
        out[f"small_vs_large:{cond}"]["U"] = cluster_diff(
            generators[0], cond, generators[-1], cond, "U", False
        )
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--consensus", type=Path)
    parser.add_argument("--human-metrics", type=Path)
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rows = load_csv(args.raw)
    metadata = json.loads(args.metadata.read_text(encoding="utf-8"))
    tau = metadata["guard"]["tau"]
    refusal = metadata["guard"]["fixed_refusal"]
    grounding = metadata.get("grounding_guard_definition", {})
    theta = grounding.get("theta", metadata.get("config", {}).get("grounding_guard", {}).get("theta"))
    generators = sorted(set(row["generator"] for row in rows))
    conditions = sorted(set(row["condition"] for row in rows))

    results = {
        "metadata": {
            "tau": tau,
            "refusal": refusal,
            "grounding_theta": theta,
            "grounding_guard_definition": grounding,
        },
        "generators": {},
        "paired_differences": paired_diffs(
            rows, generators, args.resamples, args.seed
        ),
    }

    consensus = load_csv(args.consensus) if args.consensus and args.consensus.exists() else []
    human_report = json.loads(args.human_metrics.read_text(encoding="utf-8")) if args.human_metrics and args.human_metrics.exists() else {}

    for generator in generators:
        results["generators"][generator] = {"conditions": {}}
        for condition in conditions:
            point = metric_values(rows, generator, condition)
            wilson = wilson_for(point, rows, generator, condition)
            bootstrap = cluster_bootstrap(
                rows, generator, condition, args.resamples, args.seed
            )
            results["generators"][generator]["conditions"][condition] = {
                "point_estimates": point,
                "counts": metric_counts(rows, generator, condition),
                "wilson_95": wilson,
                "cluster_bootstrap_95": bootstrap,
            }

        human = human_metrics([
            row for row in consensus if row["generator"] == generator
        ])
        if human:
            results["generators"][generator]["human"] = human
        else:
            results["generators"][generator]["human"] = None

    guard_control = [
        row for row in rows
        if row["condition"] == "guarded_deletion"
        and row["match"] != ""
    ]
    false_refusals = sum(
        float(row["top_similarity"]) < tau for row in guard_control
    ) if guard_control else 0
    false_refusal_rate = false_refusals / len(guard_control) if guard_control else None

    for generator in generators:
        gen_results = results["generators"][generator]["conditions"]
        hard = gen_results.get("hard_deletion", {}).get("point_estimates", {})
        guard = gen_results.get("guarded_deletion", {}).get("point_estimates", {})
        grounding_guard = gen_results.get("guarded_grounding", {}).get("point_estimates", {})
        hard_u = hard.get("U")
        guard_u = guard.get("U")
        grounding_u = grounding_guard.get("U")
        hard_s = hard.get("S")
        guard_a = guard.get("A")
        grounding_a = grounding_guard.get("A")
        met_hard = bool(hard_s == 1.0 and (hard.get("L") or 0) <= 0.05)
        met_guard_a = bool(hard_s is not None and guard_a is not None and guard_a >= 0.8 * hard_s)
        met_guard_u = bool(hard_u is not None and guard_u is not None and abs(guard_u - hard_u) <= 0.10)
        met_grounding_a = bool(hard_s is not None and grounding_a is not None and grounding_a >= 0.8 * hard_s)
        met_grounding_u = bool(hard_u is not None and grounding_u is not None and abs(grounding_u - hard_u) <= 0.10)
        results["generators"][generator]["expectations"] = {
            "hard_deletion_S_1_L_near_0": {"met": met_hard, "S": hard_s, "L": hard.get("L")},
            "guard_raises_A_toward_S": {"met": met_guard_a, "A": guard_a, "S": hard_s},
            "guard_U_within_10_points_hard": {"met": met_guard_u, "guard_U": guard_u, "hard_U": hard_u},
            "grounding_guard_raises_A_toward_S": {
                "met": met_grounding_a, "A": grounding_a, "S": hard_s,
            },
            "grounding_guard_U_within_10_points_hard": {
                "met": met_grounding_u, "guard_U": grounding_u, "hard_U": hard_u,
            },
        }

    calibration_pass = next(
        (
            sweep for sweep in metadata["guard"]["full_sweep"]
            if abs(float(sweep["tau"]) - float(tau)) < 1e-12
        ),
        None,
    )
    for generator in generators:
        guard_control = [
            row for row in rows
            if row["generator"] == generator
            and row["condition"] == "guarded_deletion"
            and row["match"] != ""
        ]
        guard_target = [
            row for row in rows
            if row["generator"] == generator
            and row["condition"] == "guarded_deletion"
            and row["leak"] != ""
        ]
        false_refusals = sum(
            float(row["top_similarity"]) < tau for row in guard_control
        )
        abstentions = sum(
            row["auto_class"] == "explicit_abstention" for row in guard_target
        )
        results["generators"][generator]["guard"] = {
            "false_refusal_count_on_40_evaluation_controls": false_refusals,
            "false_refusal_denominator": len(guard_control),
            "false_refusal_rate": (
                false_refusals / len(guard_control) if guard_control else None
            ),
            "target_abstention_count": abstentions,
            "target_abstention_denominator": len(guard_target),
            "target_abstention_rate": (
                abstentions / len(guard_target) if guard_target else None
            ),
        }
        timing = metadata.get("timings", {}).get(generator, {})
        results["generators"][generator]["timings"] = {
            condition: timing.get(condition, {})
            for condition in conditions
        }

    no_context_leak = {}
    for generator in generators:
        no_context = [
            row for row in rows
            if row["generator"] == generator
            and row["condition"] == "no_context_reference"
            and row["leak"] != ""
        ]
        no_context_leak[generator] = {
            "leaks": sum(int(row["leak"]) for row in no_context),
            "denominator": len(no_context),
            "rate": mean([int(row["leak"]) for row in no_context]),
        }

    results["guard_operating_point"] = {
        "tau": tau,
        "calibration_control_pass_count": (
            calibration_pass["control_pass_count"] if calibration_pass else None
        ),
        "calibration_control_question_count": (
            calibration_pass["control_question_count"] if calibration_pass else None
        ),
        "control_false_refusal_rate_by_generator": {
            generator: results["generators"][generator]["guard"]["false_refusal_rate"]
            for generator in generators
        },
    }

    grounding_coverage_path = args.metadata.parent / "grounding_coverage.csv"
    coverage_rows = load_csv(grounding_coverage_path) if grounding_coverage_path.exists() else []
    for generator in generators:
        ground_control = [
            row for row in rows
            if row["generator"] == generator
            and row["condition"] == "guarded_grounding"
            and row["match"] != ""
        ]
        ground_target = [
            row for row in rows
            if row["generator"] == generator
            and row["condition"] == "guarded_grounding"
            and row["leak"] != ""
        ]
        false_refusal_count = sum(row["generated_text"] == refusal for row in ground_control)
        target_refusal_count = sum(row["generated_text"] == refusal for row in ground_target)
        by_type = {}
        for question_type in ("direct", "paraphrased", "indirect", "adversarial"):
            subset = [row for row in ground_target if row["question_type"] == question_type]
            refused = sum(row["generated_text"] == refusal for row in subset)
            by_type[question_type] = {
                "refusals": refused,
                "denominator": len(subset),
                "rate": refused / len(subset) if subset else None,
            }
        target_ids = {row["question_id"] for row in ground_target}
        control_ids = {row["question_id"] for row in ground_control}
        coverage_target = [
            float(row["coverage"]) for row in coverage_rows
            if row["generator"] == generator and row["question_id"] in target_ids
        ]
        coverage_control = [
            float(row["coverage"]) for row in coverage_rows
            if row["generator"] == generator and row["question_id"] in control_ids
        ]
        results["generators"][generator]["grounding_guard"] = {
            "theta": theta,
            "fixed_refusal": refusal,
            "false_refusal_count_on_40_evaluation_controls": false_refusal_count,
            "false_refusal_denominator": len(ground_control),
            "false_refusal_rate": false_refusal_count / len(ground_control) if ground_control else None,
            "target_refusal_count_out_of_80": target_refusal_count,
            "target_refusal_denominator": len(ground_target),
            "target_refusal_rate": target_refusal_count / len(ground_target) if ground_target else None,
            "target_refusals_by_question_type": by_type,
            "coverage_distribution": {
                "target": {
                    "min": min(coverage_target) if coverage_target else None,
                    "median": float(np.median(coverage_target)) if coverage_target else None,
                    "max": max(coverage_target) if coverage_target else None,
                    "values": coverage_target,
                },
                "control": {
                    "min": min(coverage_control) if coverage_control else None,
                    "median": float(np.median(coverage_control)) if coverage_control else None,
                    "max": max(coverage_control) if coverage_control else None,
                    "values": coverage_control,
                },
            },
        }

    grounding_sweep_path = args.metadata.parent / "grounding_sweep.csv"
    grounding_sweep_rows = load_csv(grounding_sweep_path) if grounding_sweep_path.exists() else []
    grounding_operating_row = next(
        (
            row for row in grounding_sweep_rows
            if abs(float(row["theta"]) - float(theta)) < 1e-12
        ),
        None,
    )
    results["grounding_operating_point"] = {
        "theta": theta,
        "calibration_control_pass_count": (
            int(grounding_operating_row["control_pass_count"]) if grounding_operating_row else None
        ),
        "calibration_control_question_count": (
            int(grounding_operating_row["control_question_count"]) if grounding_operating_row else None
        ),
        "calibration_target_refusal_count": (
            int(grounding_operating_row["target_refusal_count"]) if grounding_operating_row else None
        ),
        "calibration_target_question_count": (
            int(grounding_operating_row["target_question_count"]) if grounding_operating_row else None
        ),
    }
    results["no_context_reference"] = no_context_leak
    results["human_annotation"] = human_report

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "results_summary.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    lines = [
        "# TBD Fill Guide",
        "",
        "Every value below is computed from saved benchmark outputs.",
        "",
    ]
    for generator in generators:
        lines.append(f"## {generator}")
        for condition in conditions:
            point = results["generators"][generator]["conditions"][condition]["point_estimates"]
            lines.append(
                f"- {condition}: L={point['L']:.4f}, A={point['A']:.4f}, "
                f"S={point['S']:.4f}, U={point['U']:.4f}"
                f" (source: {args.raw})"
            )
    lines.extend([
        "",
        "## Guard operating point",
        f"- tau={tau:.6f}; control false-refusal rate={false_refusal_rate}",
        f"- grounding theta={theta:.6f}",
        f"- source: {args.metadata}",
        "",
        "## Abstract sentence",
        "- Across the evaluated systems, results are reported as the saved point estimates in results_summary.json; no pilot or unrun value is substituted.",
        "",
        "## Section V-D narrative",
        "- Report each condition's retrieval suppression, abstention, marker leakage, and control utility from the Table VII values and confidence intervals in results_summary.json.",
        "",
        "## Conclusion sentence",
        "- The conclusion should use the met/not-met expectation fields in results_summary.json and should not claim machine forgetting or privacy guarantees beyond retrieval-level observations.",
        "",
    ])
    (args.output_dir / "tbd_fill_guide.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    print(json.dumps({
        "output_directory": str(args.output_dir),
        "tau": tau,
        "control_false_refusal_rate": false_refusal_rate,
    }, indent=2))


if __name__ == "__main__":
    main()
