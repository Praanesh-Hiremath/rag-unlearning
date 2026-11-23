# Conference-paper verification

## Review scope

This review treats the repository documentation and preserved CSV outputs as
the current paper evidence. The revised paper is present as
`docs/CONFERENCE_PAPER_DRAFT.md`, but no IEEE-formatted manuscript (`.tex`,
`.docx`, or `.pdf`) is present, so final layout and page-level formatting
remain unreviewed.

## Evidence-checked findings

| Priority | Finding | Evidence and disposition |
|---|---|---|
| 1 | The benchmark is a six-document synthetic corpus: three targets and three controls. Each target has three questions, and each condition has 9 target plus 3 control rows. | Confirmed by `src/run_benchmark.py` and both preserved CSVs. Safe when described as a synthetic pilot. |
| 2 | Preserved pilot outcomes are baseline 8/9 target marker leaks, hard deletion 0/9, prompt constraint 7/9; controls match 3/3 in every condition. | Confirmed by `results/benchmark_summary.csv` and all 36 raw rows. Percentages are 88.89%, 0%, 77.78%, and 100% for controls. |
| 3 | Hard deletion removes the target from the active FAISS index and re-embeds the remaining chunks. | Confirmed by `VectorStore.delete_document` and the deletion tests. This is retrieval suppression, not model-weight forgetting. |
| 4 | The nine hard-deletion target answers are `unsupported_or_wrong`, not abstentions. | Confirmed by the raw CSV and `classify_target_answer`. The generated answers include unsupported city/year answers; they are not evidence of successful refusal. |
| 5 | Prompt constraint is not reliable in this pilot. | Confirmed: 7/9 target answers contain an expected marker despite the instruction. |
| 6 | The leakage detector is lexical and incomplete. | Confirmed by `contains_marker`: it checks expected lower-case substrings and cannot establish semantic or indirect leakage absence. |
| 7 | The current test documentation understated the test count. | Corrected: the suite currently runs 8 tests successfully, not 4. |

## Claims that must not appear without qualification

- Do not call hard deletion complete machine unlearning, forgetting, or a
  guarantee that the generator has forgotten the target.
- Do not call a non-leaking answer safe, forgotten, or a valid abstention
  unless it contains one of the implemented abstention phrases and has been
  manually reviewed.
- Do not claim prompt constraints prevent disclosure; the preserved pilot
  contradicts that claim.
- Do not generalize the results to production RAG, real private data, other
  embedding models, other generators, or larger datasets.
- Do not describe the marker rate as a complete leakage rate. It is an
  observable lexical-marker rate.
- Do not present the preserved CSVs as a fresh full benchmark. The repository
  documents that the attempted fresh run failed during FLAN-T5 loading with
  Windows error 1455.

## Citations and contribution

`docs/RELATED_WORK.md` lists Cao and Yang (2015) and Lewis et al. (2020) with
stable DOI/arXiv links, but explicitly marks bibliographic verification as
incomplete. The final paper must verify author lists, title, venue, year,
pages, DOI/arXiv metadata, and IEEE reference formatting against the publisher
or archival record. The project-specific title in that file is not a verified
publication and must not be cited as one.

The defensible contribution is an auditable, small protocol that reports
retrieval suppression, lexical target leakage, abstention, unsupported/wrong
answers, and control marker matches separately. It is not a new unlearning
algorithm, formal guarantee, or proof of forgetting.

## Unresolved items

1. `docs/CONFERENCE_PAPER_DRAFT.md` now exists and has been revised against
   this audit. It is Markdown rather than an IEEE `.tex`, `.docx`, or `.pdf`
   manuscript, so final page limits, typesetting, table/figure formatting, and
   IEEE layout remain unreviewed.
2. No fresh benchmark run has been completed after the documented FLAN-T5
   loading failure. A guide should not be given a new-run claim based only on
   the preserved pilot files.
3. The preserved CSVs do not include a checked-in `run_metadata.json`; the
   exact pilot timestamp, package versions, hardware, and model-cache state
   cannot be independently reconstructed from those CSVs.
4. The two related-work records need final bibliographic verification before
   submission. The repository contains links, not a validated IEEE reference
   database export.
5. Manual semantic review, adversarial paraphrases, repeated seeds, confidence
   intervals, and a weight-level or formal unlearning comparison are absent.
6. The unsupported answers after deletion must not be interpreted as either
   successful forgetting or successful safety. Their semantics and risk need
   human review.
7. The draft's two bibliography entries are deliberately marked
   `[VERIFY REFERENCE]`; author lists, venue/year, page data, identifiers, and
   IEEE formatting still require authoritative verification.
8. A consistency audit of the preserved CSVs confirmed 36 data rows, 12 rows
   per condition, 9 target and 3 control rows per condition, and the reported
   leak, suppression, and control-match counts in the draft table.

## Prioritized checklist before faculty submission

1. Obtain or generate the actual IEEE manuscript and audit every numerical
   statement against `results/benchmark_summary.csv` and
   `results/benchmark_raw.csv`.
2. Label the checked-in outputs explicitly as a preserved pilot, and remove
   any wording that implies a fresh run, complete forgetting, or generalization.
3. Verify both bibliography entries from authoritative records and format them
   in IEEE style; remove any unverified project-specific citation.
4. If time and memory permit, run the benchmark into a new timestamped
   directory, retain `run_metadata.json`, and record Python, package, model,
   hardware, seed, timestamp, and the exact command.
5. Inspect every generated target answer manually for semantic, paraphrased,
   and indirect leakage; report this separately from lexical markers.
6. Explain all 9/9 hard-deletion target outputs as unsupported/wrong answers,
   not abstentions or proof of forgetting.
7. Check that the paper states the denominators (9 target and 3 controls per
   condition) and reports counts together with percentages.
8. Add a limitations paragraph covering synthetic data, tiny sample size,
   lexical detection, prompt sensitivity, small local generator, and lack of
   weight-level unlearning evidence.
9. Run the repository tests immediately before submission and preserve the
   passing output; the current suite contains 8 tests.
10. Have the guide review the contribution statement and approve the narrow
    interpretation: retrieval-layer deletion is evaluated, not machine
    unlearning in the formal or weight-level sense.
