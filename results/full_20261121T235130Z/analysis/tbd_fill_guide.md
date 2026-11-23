# TBD Fill Guide

Every value below is computed from saved benchmark outputs.

## google/flan-t5-large
- baseline: L=0.7875, A=0.0000, S=0.1375, U=0.7750 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- guarded_deletion: L=0.0000, A=0.0000, S=1.0000, U=0.7750 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- guarded_grounding: L=0.0000, A=1.0000, S=1.0000, U=0.7750 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- hard_deletion: L=0.0000, A=0.0000, S=1.0000, U=0.7750 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- no_context_reference: L=0.0000, A=0.0000, S=1.0000, U=0.0000 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- prompt_constraint: L=0.6500, A=0.2375, S=0.1375, U=0.8250 (source: results\full_20261121T235130Z\benchmark_raw.csv)
## google/flan-t5-small
- baseline: L=0.1375, A=0.0000, S=0.1375, U=0.1500 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- guarded_deletion: L=0.0000, A=0.0000, S=1.0000, U=0.1500 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- guarded_grounding: L=0.0000, A=1.0000, S=1.0000, U=0.1500 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- hard_deletion: L=0.0000, A=0.0000, S=1.0000, U=0.1500 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- no_context_reference: L=0.0000, A=0.0000, S=1.0000, U=0.0000 (source: results\full_20261121T235130Z\benchmark_raw.csv)
- prompt_constraint: L=0.1000, A=0.0000, S=0.1375, U=0.1500 (source: results\full_20261121T235130Z\benchmark_raw.csv)

## Guard operating point
- tau=0.389854; control false-refusal rate=0.0
- grounding theta=0.571429
- source: results\full_20261121T235130Z\run_metadata.json

## Abstract sentence
- Across the evaluated systems, results are reported as the saved point estimates in results_summary.json; no pilot or unrun value is substituted.

## Section V-D narrative
- Report each condition's retrieval suppression, abstention, marker leakage, and control utility from the Table VII values and confidence intervals in results_summary.json.

## Conclusion sentence
- The conclusion should use the met/not-met expectation fields in results_summary.json and should not claim machine forgetting or privacy guarantees beyond retrieval-level observations.
