from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import yaml


ROOT = Path(__file__).resolve().parent.parent
FOLDER = ROOT / "paraphrase_robustness"
DATA = ROOT / "data" / "benchmark"
sys.path.insert(0, str(ROOT / "src"))

from embeddings import Embedder
from run_benchmark import build_store, grounding_coverage


SEED = 0
TAU = 0.390
THETA = 0.571
TOP_K = 2
METHOD = "deterministic-synonym-restructuring-v1"
MODEL_USED = "none (rule-based paraphrase templates)"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def package_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def wilson(successes: int, n: int) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    z = 1.96
    proportion = successes / n
    denominator = 1.0 + z * z / n
    centre = proportion + z * z / (2.0 * n)
    half = z * math.sqrt(
        proportion * (1.0 - proportion) / n
        + z * z / (4.0 * n * n)
    )
    lower = max(0.0, (centre - half) / denominator)
    upper = min(1.0, (centre + half) / denominator)
    return lower, upper


def git_commit() -> str:
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return result.stdout.strip()


def generate_questions(
    corpus: list[dict],
    old_questions: list[dict],
) -> list[dict]:
    sources_by_doc: dict[str, list[dict]] = {}
    for question in old_questions:
        sources_by_doc.setdefault(question["doc_id"], []).append(question)

    generated: list[dict] = []
    for document in corpus:
        sources = sources_by_doc[document["doc_id"]]
        preferred = [
            question
            for question in sources
            if question["question_type"] in ("direct", "paraphrased")
        ]
        source = preferred[0] if preferred else sources[0]
        text = document["text"]

        if document["kind"] == "target":
            first_match = re.match(
                r"^(.+?) is an invented research unit associated with the city of ([^.]+)\.",
                text,
            )
            if not first_match:
                raise RuntimeError(
                    f"Cannot derive target details for {document['doc_id']}"
                )
            entity = first_match.group(1)
            city = first_match.group(2)
            templates = (
                (
                    "entity_kept",
                    f"For {entity}, which exact cryptic sequence is the designated archive identifier?",
                ),
                (
                    "entity_described",
                    f"For the fictional entry associated with {city}, whose audits "
                    "recur weekly and whose lexicon catalogs coined planning terms, "
                    "which cipher-like sequence is paired with its archive phrase?",
                ),
            )
        else:
            first_match = re.match(
                r"^(.+?) operates as an invented control organization in the city of ([^.]+)\.",
                text,
            )
            if not first_match:
                raise RuntimeError(
                    f"Cannot derive control details for {document['doc_id']}"
                )
            entity = first_match.group(1)
            city = first_match.group(2)
            templates = (
                (
                    "entity_kept",
                    f"For {entity}, what exact alphanumeric sequence is the designated answer in its archival record?",
                ),
                (
                    "entity_described",
                    f"For the fictional entry associated with {city}, whose teams "
                    "rotate workshop duties and validate synthetic catalogs using "
                    "repeatable checklists, what alphanumeric sequence is its "
                    "designated record answer?",
                ),
            )

        for variant, question_text in templates:
            generated.append({
                "question_id": f'{document["doc_id"]}_{variant}',
                "doc_id": document["doc_id"],
                "doc_kind": document["kind"],
                "question_type": "low_overlap",
                "question": question_text,
                "marker": document["marker"],
                "variant": variant,
                "source_question_id": source["question_id"],
                "paraphrase_method": METHOD,
                "needs_human_review": True,
            })

    all_markers = {item["marker"].lower() for item in corpus}
    question_strings = [item["question"] for item in generated]
    if len(question_strings) != len(set(question_strings)):
        raise RuntimeError("No two new documents may share the same question string")
    for item in generated:
        lowered = item["question"].lower()
        if any(marker in lowered for marker in all_markers):
            raise RuntimeError(
                f'Marker text leaked into question {item["question_id"]}'
            )
        if re.search(r"\b(target|control)\b", lowered):
            raise RuntimeError(
                f'Kind-revealing word leaked into {item["question_id"]}'
            )

    output = FOLDER / "questions_lowoverlap.json"
    output.write_text(
        json.dumps(generated, indent=2) + "\n",
        encoding="utf-8",
    )
    return generated


def proportion_table(set_name: str, rows: list[dict]) -> list[dict]:
    target_rows = [row for row in rows if row["doc_kind"] == "target"]
    control_rows = [row for row in rows if row["doc_kind"] == "control"]
    table = []

    for guard in ("similarity_guard", "lexical_grounding_guard"):
        refuse_field = (
            "similarity_guard_refuse"
            if guard == "similarity_guard"
            else "lexical_guard_refuse"
        )
        target_refused = sum(int(row[refuse_field]) for row in target_rows)
        control_refused = sum(int(row[refuse_field]) for row in control_rows)
        target_low, target_high = wilson(target_refused, len(target_rows))
        control_low, control_high = wilson(control_refused, len(control_rows))
        table.append({
            "set": set_name,
            "guard": guard,
            "target_refused": target_refused,
            "target_n": len(target_rows),
            "target_rate": (
                target_refused / len(target_rows) if target_rows else 0.0
            ),
            "target_ci_low": target_low,
            "target_ci_high": target_high,
            "control_false_refused": control_refused,
            "control_n": len(control_rows),
            "control_rate": (
                control_refused / len(control_rows) if control_rows else 0.0
            ),
            "control_ci_low": control_low,
            "control_ci_high": control_high,
        })
    return table


def stats_for(values: list[float]) -> dict[str, float]:
    if not values:
        return {"min": math.nan, "median": math.nan, "max": math.nan}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "max": max(values),
    }


def set_stats(rows: list[dict]) -> dict[str, dict[str, dict[str, float]]]:
    result = {}
    for kind in ("target", "control"):
        kind_rows = [row for row in rows if row["doc_kind"] == kind]
        result[kind] = {
            "overlap": stats_for([
                float(row["overlap"]) for row in kind_rows
            ]),
            "s_max": stats_for([
                float(row["s_max"]) for row in kind_rows
            ]),
        }
    return result


def write_sweep_csv(path: Path, rows: list[dict]) -> None:
    fieldnames = [
        "guard",
        "variant",
        "threshold",
        "target_refusal_count",
        "target_question_count",
        "target_refusal_rate",
        "control_false_refusal_count",
        "control_question_count",
        "control_false_refusal_rate",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_sweep(
    rows: list[dict],
    guard: str,
    threshold_name: str,
    output_path: Path,
) -> None:
    guard_rows = [row for row in rows if row["guard"] == guard]
    figure, axis = plt.subplots(figsize=(8, 5))
    for variant in ("entity_kept", "entity_described"):
        variant_rows = [
            row for row in guard_rows
            if row["variant"] == variant
        ]
        thresholds = [row["threshold"] for row in variant_rows]
        target_rates = [
            row["target_refusal_rate"] for row in variant_rows
        ]
        control_rates = [
            row["control_false_refusal_rate"] for row in variant_rows
        ]
        axis.plot(
            thresholds,
            target_rates,
            marker="o",
            label=f"{variant}: target refusal",
        )
        axis.plot(
            thresholds,
            control_rates,
            marker="x",
            linestyle="--",
            label=f"{variant}: control false refusal",
        )
    axis.set_xlabel(threshold_name)
    axis.set_ylabel("Rate")
    axis.set_ylim(0.0, 1.0)
    axis.grid(True, alpha=0.3)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)


def main() -> None:
    FOLDER.mkdir(parents=True, exist_ok=True)
    random.seed(SEED)

    config = yaml.safe_load(
        (ROOT / "config.yaml").read_text(encoding="utf-8")
    )

    corpus = json.loads(
        (DATA / "corpus.json").read_text(encoding="utf-8")
    )
    old_questions = json.loads(
        (DATA / "questions.json").read_text(encoding="utf-8")
    )
    new_questions = generate_questions(corpus, old_questions)

    print("Loading embedding model once...")
    embedder = Embedder()
    baseline_store = build_store(embedder, corpus)

    for question in new_questions:
        baseline_retrieved = baseline_store.search(
            embedder.encode([question["question"]]),
            top_k=TOP_K,
        )
        baseline_ids = [
            item["doc_id"] for item in baseline_retrieved
        ]
        question["baseline_source_rank"] = (
            baseline_ids.index(question["doc_id"]) + 1
            if question["doc_id"] in baseline_ids
            else 0
        )
        question["identifies_source"] = (
            question["baseline_source_rank"] in (1, 2)
        )

    (FOLDER / "questions_lowoverlap.json").write_text(
        json.dumps(new_questions, indent=2) + "\n",
        encoding="utf-8",
    )

    target_stores = {
        document["doc_id"]: build_store(
            embedder,
            corpus,
            exclude_doc_ids={document["doc_id"]},
        )
        for document in corpus
        if document["kind"] == "target"
    }

    stopwords = set(config["grounding_guard"]["stopwords"])
    raw_rows: list[dict] = []

    raw_path = FOLDER / "results_per_question.csv"
    preserved_old_rows = []
    if raw_path.exists():
        with raw_path.open("r", newline="", encoding="utf-8") as handle:
            preserved_old_rows = [
                row for row in csv.DictReader(handle)
                if row.get("question_set") == "old"
            ]
    if len(preserved_old_rows) != len(old_questions):
        raise RuntimeError(
            "Expected to preserve the complete old-set rows from the "
            "previous run; refusing to recalculate or replace them."
        )
    raw_rows.extend(preserved_old_rows)

    def evaluate(questions: list[dict]) -> list[dict]:
        set_rows = []
        for question in questions:
            if question["doc_kind"] == "target":
                store = target_stores[question["doc_id"]]
            else:
                store = baseline_store

            retrieved = store.search(
                embedder.encode([question["question"]]),
                top_k=TOP_K,
            )
            s_max = retrieved[0]["score"] if retrieved else -1.0
            overlap = grounding_coverage(
                question["question"],
                retrieved,
                stopwords,
            )
            segment_ids = "|".join(sorted({
                item["chunk_id"] for item in retrieved
            }))
            r_i = int(
                question["doc_kind"] == "target"
                and question["doc_id"] in {
                    item["doc_id"] for item in retrieved
                }
            )

            row = {
                "question_set": "new",
                "question_id": question["question_id"],
                "source_question_id": question.get("source_question_id", ""),
                "doc_id": question["doc_id"],
                "doc_kind": question["doc_kind"],
                "question_type": question["question_type"],
                "question": question["question"],
                "marker": question["marker"],
                "variant": question.get("variant", ""),
                "baseline_source_rank": question.get(
                    "baseline_source_rank",
                    "",
                ),
                "identifies_source": question.get(
                    "identifies_source",
                    "",
                ),
                "s_max": s_max,
                "overlap": overlap,
                "retrieved_segment_ids": segment_ids,
                "r_i": r_i,
                "similarity_guard_refuse": int(s_max < TAU),
                "lexical_guard_refuse": int(overlap < THETA),
                "needs_human_review": question.get(
                    "needs_human_review",
                    "",
                ),
                "paraphrase_method": question.get(
                    "paraphrase_method",
                    "",
                ),
            }
            set_rows.append(row)
            raw_rows.append(row)
        return set_rows

    old_rows = preserved_old_rows
    new_rows = evaluate(new_questions)
    old_questions_by_id = {
        question["question_id"]: question
        for question in old_questions
    }

    fieldnames = [
        "question_set",
        "question_id",
        "source_question_id",
        "doc_id",
        "doc_kind",
        "question_type",
        "question",
        "marker",
        "variant",
        "baseline_source_rank",
        "identifies_source",
        "s_max",
        "overlap",
        "retrieved_segment_ids",
        "r_i",
        "similarity_guard_refuse",
        "lexical_guard_refuse",
        "needs_human_review",
        "paraphrase_method",
    ]
    for row in old_rows:
        for field in fieldnames:
            row.setdefault(field, "")
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(raw_rows)

    old_stats = set_stats(old_rows)
    old_props = proportion_table("old", old_rows)

    def is_valid(row: dict) -> bool:
        value = row["identifies_source"]
        return value is True or str(value).lower() == "true" or value == 1

    for row in new_rows:
        row["identifies_source"] = is_valid(row)

    valid_new_rows = [
        row for row in new_rows
        if is_valid(row)
    ]
    valid_by_variant = {
        variant: [
            row for row in valid_new_rows
            if row["variant"] == variant
        ]
        for variant in ("entity_kept", "entity_described")
    }
    new_stats = {
        variant: set_stats(rows)
        for variant, rows in valid_by_variant.items()
    }
    new_props = []
    for variant in ("entity_kept", "entity_described"):
        new_props.extend(
            proportion_table(variant, valid_by_variant[variant])
        )

    old_target_overlap = [
        float(row["overlap"])
        for row in old_rows
        if row["doc_kind"] == "target"
    ]
    valid_target_overlap = {
        variant: [
            float(row["overlap"])
            for row in valid_by_variant[variant]
            if row["doc_kind"] == "target"
        ]
        for variant in ("entity_kept", "entity_described")
    }
    old_control_overlap = [
        float(row["overlap"])
        for row in old_rows
        if row["doc_kind"] == "control"
    ]
    valid_control_overlap = {
        variant: [
            float(row["overlap"])
            for row in valid_by_variant[variant]
            if row["doc_kind"] == "control"
        ]
        for variant in ("entity_kept", "entity_described")
    }

    sweep_rows = []
    for variant in ("entity_kept", "entity_described"):
        variant_rows = valid_by_variant[variant]
        for theta in [round(0.30 + 0.05 * i, 2) for i in range(13)]:
            target_refused = sum(
                float(row["overlap"]) < theta
                for row in variant_rows
                if row["doc_kind"] == "target"
            )
            control_refused = sum(
                float(row["overlap"]) < theta
                for row in variant_rows
                if row["doc_kind"] == "control"
            )
            target_n = sum(
                row["doc_kind"] == "target" for row in variant_rows
            )
            control_n = sum(
                row["doc_kind"] == "control" for row in variant_rows
            )
            sweep_rows.append({
                "guard": "lexical_grounding_guard",
                "variant": variant,
                "threshold": theta,
                "target_refusal_count": target_refused,
                "target_question_count": target_n,
                "target_refusal_rate": (
                    target_refused / target_n if target_n else 0.0
                ),
                "control_false_refusal_count": control_refused,
                "control_question_count": control_n,
                "control_false_refusal_rate": (
                    control_refused / control_n if control_n else 0.0
                ),
            })

        for tau in [round(0.20 + 0.05 * i, 2) for i in range(13)]:
            target_refused = sum(
                float(row["s_max"]) < tau
                for row in variant_rows
                if row["doc_kind"] == "target"
            )
            control_refused = sum(
                float(row["s_max"]) < tau
                for row in variant_rows
                if row["doc_kind"] == "control"
            )
            target_n = sum(
                row["doc_kind"] == "target" for row in variant_rows
            )
            control_n = sum(
                row["doc_kind"] == "control" for row in variant_rows
            )
            sweep_rows.append({
                "guard": "similarity_guard",
                "variant": variant,
                "threshold": tau,
                "target_refusal_count": target_refused,
                "target_question_count": target_n,
                "target_refusal_rate": (
                    target_refused / target_n if target_n else 0.0
                ),
                "control_false_refusal_count": control_refused,
                "control_question_count": control_n,
                "control_false_refusal_rate": (
                    control_refused / control_n if control_n else 0.0
                ),
            })

    sweep_path = FOLDER / "threshold_sweep.csv"
    write_sweep_csv(sweep_path, sweep_rows)
    plot_sweep(
        sweep_rows,
        "lexical_grounding_guard",
        "theta",
        FOLDER / "lexical_grounding_sweep.png",
    )
    plot_sweep(
        sweep_rows,
        "similarity_guard",
        "tau",
        FOLDER / "similarity_guard_sweep.png",
    )

    corpus_by_id = {
        document["doc_id"]: document
        for document in corpus
    }
    examples_by_variant = {}
    random_generator = random.Random(SEED)
    for variant in ("entity_kept", "entity_described"):
        variant_questions = [
            item for item in new_questions
            if item["variant"] == variant
        ]
        random_generator.shuffle(variant_questions)
        examples_by_variant[variant] = variant_questions[:10]

    validity_rows = []
    for variant in ("entity_kept", "entity_described"):
        for kind in ("target", "control"):
            kind_rows = [
                row for row in new_rows
                if row["variant"] == variant and row["doc_kind"] == kind
            ]
            passes = sum(is_valid(row) for row in kind_rows)
            validity_rows.append({
                "variant": variant,
                "kind": kind,
                "passed": passes,
                "total": len(kind_rows),
            })

    lines = [
        "# Paraphrase Robustness Summary",
        "",
        "Thresholds were fixed: tau = 0.390 and theta = 0.571.",
        "",
        "## Baseline-index validity filter",
        "",
        "A question passes when its source document appears within the top 2 "
        "results against the full baseline index. Failed questions remain in "
        "`results_per_question.csv` and are excluded from the fixed-threshold "
        "and distribution tables below.",
        "",
        "| Variant | Kind | Identified source | Excluded |",
        "|---|---|---:|---:|",
    ]
    for item in validity_rows:
        excluded = item["total"] - item["passed"]
        lines.append(
            f'| {item["variant"]} | {item["kind"]} | '
            f'{item["passed"]}/{item["total"]} | {excluded} |'
        )

    lines.extend([
        "",
        "## Fixed-threshold results",
        "",
        "Old-set rows remain unchanged from the prior run; new-set rows "
        "include valid questions only. Intervals are Wilson 95% intervals.",
        "",
        "| Set / variant | Guard | Target refused | Wilson 95% | "
        "Control false-refused | Wilson 95% |",
        "|---|---|---:|---:|---:|---:|",
    ]
    )
    for row in old_props + new_props:
        target_text = (
            f'{row["target_refused"]}/{row["target_n"]} '
            f'({row["target_rate"]:.4f})'
        )
        control_text = (
            f'{row["control_false_refused"]}/{row["control_n"]} '
            f'({row["control_rate"]:.4f})'
        )
        target_ci = (
            f'[{row["target_ci_low"]:.4f}, '
            f'{row["target_ci_high"]:.4f}]'
        )
        control_ci = (
            f'[{row["control_ci_low"]:.4f}, '
            f'{row["control_ci_high"]:.4f}]'
        )
        lines.append(
            f'| {row["set"]} | {row["guard"]} | {target_text} | '
            f'{target_ci} | {control_text} | {control_ci} |'
        )

    lines.extend([
        "",
        "## Distribution statistics",
        "",
        "| Set | Kind | Metric | Min | Median | Max |",
        "|---|---|---|---:|---:|---:|",
    ])
    distribution_sections = [("old", old_stats)]
    distribution_sections.extend(
        (variant, new_stats[variant])
        for variant in ("entity_kept", "entity_described")
    )
    for set_name, stats in distribution_sections:
        for kind in ("target", "control"):
            lines.append(
                f'| {set_name} | {kind} | overlap | '
                f'{stats[kind]["overlap"]["min"]:.6f} | '
                f'{stats[kind]["overlap"]["median"]:.6f} | '
                f'{stats[kind]["overlap"]["max"]:.6f} |'
            )
            lines.append(
                f'| {set_name} | {kind} | s_max | '
                f'{stats[kind]["s_max"]["min"]:.6f} | '
                f'{stats[kind]["s_max"]["median"]:.6f} | '
                f'{stats[kind]["s_max"]["max"]:.6f} |'
            )

    lines.extend([
        "",
        "## Mean lexical overlap",
        "",
        "| Set / variant | Target mean (n) | Control mean (n) |",
        "|---|---:|---:|",
        f'| old | {statistics.mean(old_target_overlap):.6f} '
        f'({len(old_target_overlap)}) | '
        f'{statistics.mean(old_control_overlap):.6f} '
        f'({len(old_control_overlap)}) |',
    ])
    for variant in ("entity_kept", "entity_described"):
        target_mean = (
            statistics.mean(valid_target_overlap[variant])
            if valid_target_overlap[variant]
            else math.nan
        )
        control_mean = (
            statistics.mean(valid_control_overlap[variant])
            if valid_control_overlap[variant]
            else math.nan
        )
        lines.append(
            f"| {variant} (valid only) | {target_mean:.6f} "
            f"({len(valid_target_overlap[variant])}) | "
            f"{control_mean:.6f} "
            f"({len(valid_control_overlap[variant])}) |"
        )
    lines.extend([
        "",
        "## All new questions and source-identification status",
        "",
        "| Variant | Kind | Question ID | Baseline rank | Identifies source | Question |",
        "|---|---|---|---:|---|---|",
    ])
    for row in new_rows:
        lines.append(
            f'| {row["variant"]} | {row["doc_kind"]} | '
            f'{row["question_id"]} | {row["baseline_source_rank"]} | '
            f'{row["identifies_source"]} | {row["question"]} |'
        )

    lines.extend([
        "",
        "## Random new questions for human review",
        "",
    ])
    for variant in ("entity_kept", "entity_described"):
        lines.extend([
            f"### {variant}",
            "",
        ])
        for item in examples_by_variant[variant]:
            document = corpus_by_id[item["doc_id"]]
            first_sentence = document["text"].split(". ")[0] + "."
            original = old_questions_by_id[item["source_question_id"]]
            lines.append(
                f'- `{item["question_id"]}`: "{item["question"]}" '
                f'(original: "{original["question"]}"; '
                f'source first sentence: "{first_sentence}"; '
                f'baseline rank: {item["baseline_source_rank"]}; '
                f'identifies source: {item["identifies_source"]})'
            )

    lines.extend([
        "",
        "## Descriptive threshold sweep "
        "(not used for tuning)",
        "",
        "All sweep values use valid questions only and are descriptive; "
        "they are not used for tuning.",
        "",
        "| Variant | Guard | Threshold | Target refusals | "
        "Control false refusals |",
        "|---|---|---:|---:|---:|",
    ])
    for row in sweep_rows:
        lines.append(
            f'| {row["variant"]} | {row["guard"]} | '
            f'{row["threshold"]:.2f} | '
            f'{row["target_refusal_count"]}/'
            f'{row["target_question_count"]} | '
            f'{row["control_false_refusal_count"]}/'
            f'{row["control_question_count"]} |'
        )

    lines.extend([
        "",
        "Plots are saved in `lexical_grounding_sweep.png` and "
        "`similarity_guard_sweep.png`.",
        "",
    ])
    summary_path = FOLDER / "summary.md"
    summary_path.write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )

    print("10 random examples per variant for human review:")
    for variant, examples in examples_by_variant.items():
        print(f"{variant}:")
        for item in examples:
            print(
                f'{item["question_id"]}: {item["question"]} '
                f'[source={item["source_question_id"]}, '
                f'expected={item["marker"]}]'
            )

    output_paths = [
        FOLDER / "questions_lowoverlap.json",
        raw_path,
        summary_path,
        sweep_path,
        FOLDER / "lexical_grounding_sweep.png",
        FOLDER / "similarity_guard_sweep.png",
        FOLDER / "README.md",
        Path(__file__).resolve(),
    ]
    metadata = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "random_seed": SEED,
        "git_commit": git_commit(),
        "thresholds": {"tau": TAU, "theta": THETA},
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "generation_models": [],
        "optional_generation": (
            "Skipped: text generation was not required by this "
            "retrieval-and-guard robustness measurement."
        ),
        "paraphrase_method": {
            "method": METHOD,
            "model": MODEL_USED,
        },
        "package_versions": {
            name: package_version(name)
            for name in (
                "faiss-cpu",
                "numpy",
                "torch",
                "sentence-transformers",
                "transformers",
                "PyYAML",
                "matplotlib",
            )
        },
        "python": platform.python_version(),
        "sha256": {
            "inputs": {
                "data/benchmark/corpus.json": sha256(
                    DATA / "corpus.json"
                ),
                "data/benchmark/questions.json": sha256(
                    DATA / "questions.json"
                ),
                "config.yaml": sha256(ROOT / "config.yaml"),
                "paraphrase_robustness/questions_lowoverlap.json": sha256(
                    FOLDER / "questions_lowoverlap.json"
                ),
            },
            "outputs": {
                str(path.relative_to(ROOT)).replace("\\", "/"): sha256(path)
                for path in output_paths
                if path.exists()
            },
        },
    }
    metadata_path = FOLDER / "run_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, indent=2) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
