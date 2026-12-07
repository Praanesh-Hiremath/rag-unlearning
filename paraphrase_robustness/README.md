# Paraphrase robustness test

This folder is isolated from the existing benchmark outputs. It fixes
`tau = 0.390` and `theta = 0.571` and reuses the existing benchmark retrieval,
tokenisation, and stopword functions.

From the repository root:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
python .\paraphrase_robustness\run_paraphrase_test.py
```

The script:

1. Generates `questions_lowoverlap.json` with two document-specific paraphrase
   variants per source document and marks each for human review.
2. Tests source identification against the full baseline index and records the
   source rank; failed questions remain in outputs but are excluded from
   variant-level guard tables and sweeps.
3. Preserves prior old-set rows, uses target-excluded hard-deletion stores for
   target questions, and uses the full baseline store for controls.
4. Computes per-question similarity, lexical overlap, retrieval IDs, `r_i`,
   and guard decisions without text generation.
4. Writes `results_per_question.csv`, `summary.md`, `threshold_sweep.csv`,
   `lexical_grounding_sweep.png`, `similarity_guard_sweep.png`, and
   `run_metadata.json`.

The optional FLAN-T5 runs are skipped because the requested robustness
measurement only requires retrieval and guard evaluation.
