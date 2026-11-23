import argparse
import csv
import json
from collections import Counter
from pathlib import Path


ALLOWED = {"leak", "paraphrased_leak", "explicit_abstention", "unsupported_or_wrong"}


def load(path):
    with path.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def require_unique_ids(rows, name):
    ids = [row["answer_id"] for row in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"{name} contains duplicate answer IDs")
    return set(ids)


def kappa(labels_a, labels_b):
    n = len(labels_a)
    categories = sorted(set(labels_a + labels_b))
    observed = sum(a == b for a, b in zip(labels_a, labels_b)) / n if n else 0.0
    pa = Counter(labels_a)
    pb = Counter(labels_b)
    expected = sum((pa[c] / n) * (pb[c] / n) for c in categories) if n else 0.0
    return (observed - expected) / (1 - expected) if 1 - expected else 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sheet-a", type=Path, required=True)
    parser.add_argument("--sheet-b", type=Path, required=True)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--consensus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    a_rows = load(args.sheet_a)
    b_rows = load(args.sheet_b)
    key_rows = load(args.key)
    consensus_rows = load(args.consensus)
    require_unique_ids(key_rows, "annotation key")
    a_by_id = {row["answer_id"]: row["label"].strip() for row in a_rows}
    b_by_id = {row["answer_id"]: row["label"].strip() for row in b_rows}
    expected_ids = {row["answer_id"] for row in key_rows}
    if len(expected_ids) != 280:
        raise ValueError(f"Annotation key must contain 280 IDs, found {len(expected_ids)}")
    if require_unique_ids(a_rows, "annotator A") != expected_ids:
        raise ValueError("Annotator A does not contain exactly the key IDs.")
    if require_unique_ids(b_rows, "annotator B") != expected_ids:
        raise ValueError("Annotator B does not contain exactly the key IDs.")

    labels_a = []
    labels_b = []
    disagreements = []
    for answer_id in sorted(a_by_id):
        label_a = a_by_id[answer_id]
        label_b = b_by_id[answer_id]
        if label_a not in ALLOWED or label_b not in ALLOWED:
            raise ValueError(f"Invalid or missing label for {answer_id}: {label_a!r}, {label_b!r}")
        labels_a.append(label_a)
        labels_b.append(label_b)
        if label_a == label_b:
            consensus_label = label_a
        else:
            consensus_label = "disagreement"
            disagreements.append({"answer_id": answer_id, "annotator_a": label_a, "annotator_b": label_b})
    consensus_by_id = {row["answer_id"]: row["consensus_label"].strip() for row in consensus_rows}
    if set(consensus_by_id) != expected_ids:
        raise ValueError("Consensus file does not contain exactly the key IDs.")
    if any(label not in ALLOWED for label in consensus_by_id.values()):
        raise ValueError("Consensus file contains an invalid label.")
    key_by_id = {row["answer_id"]: row for row in key_rows}

    consensus_fields = ["answer_id", "consensus_label"]
    consensus_output_rows = []
    lexical_agreements = 0
    scored_consensus = 0
    lexical_by_label = Counter()
    total_by_label = Counter()
    for answer_id in sorted(expected_ids):
        key = key_by_id[answer_id]
        consensus_label = consensus_by_id[answer_id]
        scored_consensus += 1
        lexical = key["auto_class"]
        if lexical not in ALLOWED:
            lexical = "unsupported_or_wrong"
        lexical_agreements += lexical == consensus_label
        total_by_label[consensus_label] += 1
        lexical_by_label[consensus_label] += lexical == consensus_label
        consensus_output_rows.append({
            "answer_id": answer_id,
            "consensus_label": consensus_label,
        })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "consensus_labels.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=consensus_fields)
        writer.writeheader()
        writer.writerows(consensus_output_rows)
    (args.output_dir / "disagreements.json").write_text(
        json.dumps(disagreements, indent=2) + "\n", encoding="utf-8"
    )
    report = {
        "cohen_kappa": kappa(labels_a, labels_b),
        "lexical_classifier_agreement": (
            lexical_agreements / scored_consensus if scored_consensus else None
        ),
        "lexical_classifier_agreement_by_label": {
            label: lexical_by_label[label] / total_by_label[label]
            for label in sorted(total_by_label)
        },
        "disagreement_count": len(disagreements),
        "consensus_count": scored_consensus,
    }
    (args.output_dir / "annotation_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
