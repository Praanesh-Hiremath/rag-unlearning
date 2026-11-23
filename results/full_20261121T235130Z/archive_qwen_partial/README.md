# Archived partial Qwen benchmark

This directory contains 24 Qwen baseline rows removed from the frozen two-generator benchmark. They are an incomplete attempt and are excluded from all analysis. The paper reports only `google/flan-t5-small` and `google/flan-t5-large`.

- Archived rows: 24
- Earlier session: 7 rows
- Last attempt: 17 rows
- Condition: baseline only
- Dtype: bfloat16
- Stop reason: projected runtime exceeded four hours after observed throughput degraded.
- `qwen_run.log` and the CSV disagree by 2 rows relative to the earlier reported count. The log has no timestamps sufficient to explain this; reason: **not verified**.
- Source backup: `../benchmark_raw.csv.backup_1224`
- Frozen analysis CSV: `../benchmark_raw.csv`

The archived rows have no duplicate keys and do not duplicate any FLAN key.
