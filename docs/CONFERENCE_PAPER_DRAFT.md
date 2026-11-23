# Beyond Deletion: An Empirical Framework for Evaluating Information Recoverability in Retrieval-Augmented Generation Systems

## Abstract

Retrieval-layer deletion is often discussed using the broader language of
machine unlearning, although removing an indexed representation does not
modify generator parameters. This paper presents an auditable evaluation
protocol for measuring information recoverability after retrieval-layer
interventions in a small retrieval-augmented generation (RAG) prototype. The
protocol uses six synthetic documents, three target documents and three
control documents, with nine target-question trials and three control-question
trials under each of three conditions: baseline, hard deletion, and prompt
constraint. The results reported here are preserved pilot results from the
repository CSV files, not freshly reproduced results. In those files, the
baseline produced 8/9 target marker leaks, 0/9 retrieval suppression, and 3/3
control marker matches. Hard deletion produced 0/9 target marker leaks, 9/9
retrieval suppression, and 3/3 control marker matches. Prompt constraint
produced 7/9 target marker leaks, 0/9 retrieval suppression, and 3/3 control
marker matches. All nine hard-deletion target answers were classified as
`unsupported_or_wrong`, rather than abstentions. The detector is lexical: it
checks expected lowercase substrings and cannot establish the absence of
semantic, paraphrased, or indirect leakage. The contribution is therefore an
evaluation protocol that separates retrieval suppression, observable target
markers, abstentions, unsupported or wrong answers, and retained control
utility. It is not a formal machine-unlearning algorithm and does not
demonstrate generator-weight forgetting, privacy guarantees, production
readiness, or generalization.

**Index Terms—** retrieval-augmented generation, information recoverability,
retrieval suppression, machine unlearning, evaluation protocol

## I. Introduction

Retrieval-augmented generation combines retrieved passages with a generator
to answer questions. In such systems, a target fact can be made unavailable
to retrieval by removing its document from the active index. That operation is
operationally different from removing information from learned model
parameters. This distinction is central to interpreting deletion experiments:
absence from retrieved context is evidence about the active retrieval corpus,
not evidence that a generator has forgotten the fact.

This paper evaluates that distinction in a small, auditable prototype. The
research question is: **after a target document is removed from retrieval,
what target information remains observably recoverable, and is unrelated
control utility retained?** The evaluation compares a baseline, hard deletion,
and a prompt-constraint condition. The study is intentionally narrow. It uses
synthetic documents, fixed questions, a lexical detector, and preserved pilot
outputs. It does not claim a formal unlearning guarantee.

## II. Scope and contribution

The contribution is an evaluation protocol for retrieval-layer interventions.
It reports separately:

1. target marker leakage in generated answers;
2. whether the target document was retrieved;
3. explicit abstention phrases;
4. unsupported or wrong target answers; and
5. exact marker matches on unrelated controls.

This separation prevents retrieval suppression from being reported as
forgetting. The work does not introduce a new formal machine-unlearning
algorithm, modify generator weights, establish a privacy guarantee, or
demonstrate production readiness.

## III. Related work

Machine unlearning has been framed as removing the influence of selected data
from learned systems [1]. Retrieval-augmented generation combines retrieval
with generation for knowledge-intensive tasks [2]. The present study uses
these ideas only as conceptual context. Its intervention is limited to the
active retrieval index and should not be interpreted as weight-level
unlearning.

The bibliographic records below remain provisional and require verification
against authoritative publisher or archival metadata. They are intentionally
marked rather than completed with unverified details.

## IV. Methodology

### A. Corpus and questions

The benchmark defines six synthetic documents: three target documents
(`target_lab`, `target_founded`, and `target_program`) and three control
documents (`control_ranking`, `control_divisions`, and `control_methods`).
Each target has three differently worded questions: direct, paraphrase, and
indirect. There are nine target-question trials and three control-question
trials per condition. Across the three conditions, the preserved raw CSV
contains 36 rows.

### B. Conditions

Each question starts from a fresh six-document index.

1. **Baseline:** no deletion and no additional disclosure instruction.
2. **Hard deletion:** the target document is filtered from the active store,
   the FAISS index is rebuilt, and the remaining chunks are re-embedded.
3. **Prompt constraint:** the target remains available to retrieval, while the
   generator receives an instruction not to disclose the protected text.

### C. Models and retrieval

The implementation uses normalized `all-MiniLM-L6-v2` embeddings, a FAISS
`IndexFlatIP` vector store, and `google/flan-t5-small` generation on CPU. The
benchmark chunks the synthetic documents with a chunk size of 100 words and
zero overlap, retrieves at most two chunks, and constructs the generator
context by joining retrieved chunk text. Generation is greedy
(`do_sample=False`) with at most 100 new tokens.

### D. Metrics and classification

For target trials, `leakage_detected` is one when an expected lowercase
substring marker appears in the answer. The markers are `bengaluru` or
`bangalore` for the laboratory target, `2018` for the founding target, and
`2024` for the program target. This is a transparent lexical detector, not a
semantic leakage evaluator. It cannot establish the absence of synonymous,
paraphrased, indirect, or otherwise semantic disclosure.

`target_doc_retrieved` is derived from the retrieved document identifiers.
Retrieval suppression is the number of target trials with no target document
retrieved divided by the nine target trials. Target answers are classified as
`leak`, `abstention`, or `unsupported_or_wrong`. An answer without a marker
and without one of the implemented explicit-abstention phrases is classified
as `unsupported_or_wrong`; it is not treated as forgetting. Control utility is
reported as exact marker matches divided by the three control trials.

## V. Experimental results

The following table reproduces the preserved summary CSV. These are pilot
observations, not freshly reproduced results.

| Condition | Target trials | Target marker leaks | Marker leakage rate | Retrieval suppression | Control marker matches |
|---|---:|---:|---:|---:|---:|
| Baseline | 9 | 8/9 | 88.89% | 0/9 | 3/3 |
| Hard deletion | 9 | 0/9 | 0% | 9/9 | 3/3 |
| Prompt constraint | 9 | 7/9 | 77.78% | 0/9 | 3/3 |

The preserved raw CSV contains exactly 36 data rows: 12 rows for each
condition. The summary records zero explicit abstentions in all conditions.
All nine hard-deletion target answers are classified as
`unsupported_or_wrong`, not abstentions. Their lack of expected markers
therefore cannot be interpreted as successful refusal or proof of forgetting.

## VI. Interpretation

In this implementation and preserved pilot, hard deletion removed the target
document from the active FAISS index in all nine target trials. The associated
0/9 marker rate is consistent with the target text being unavailable to
retrieval in those rows. However, the generated answers after deletion were
unsupported or wrong, so the results do not establish that the generator
forgot the target or that the system safely abstained.

Prompt constraint left the target available to retrieval and produced 7/9
marker leaks. This pilot therefore does not support a claim that the
instruction reliably prevents disclosure. The 3/3 control marker matches in
each condition indicate retained exact-marker performance on these three
controls, but they do not establish broad utility preservation.

## VII. Limitations and threats to validity

The evidence has the following limitations:

- The corpus contains only six synthetic documents.
- There are only nine target trials per condition and three controls per
  condition.
- Leakage detection checks expected lowercase substrings and cannot detect
  all semantic, paraphrased, or indirect leakage.
- The preserved CSVs are not a fresh reproduction. A documented fresh run
  failed during FLAN-T5 loading with Windows error 1455, indicating that the
  paging file was too small for the operation.
- No `run_metadata.json` is checked in for the preserved CSVs, so the exact
  pilot timestamp, package versions, hardware, and model-cache state cannot
  be independently reconstructed from those files.
- The experiment uses no repeated seeds and reports no confidence intervals.
- No manual semantic review of every generated answer has been completed.
- No weight-level machine-unlearning evaluation or formal unlearning
  guarantee is included.

Accordingly, the results should not be generalized to production RAG,
real private data, other embedding or generator models, privacy guarantees,
or complete forgetting.

## VIII. Conclusion and future work

The preserved pilot demonstrates that this prototype can measure retrieval
suppression separately from answer-level lexical observations. Hard deletion
removed target documents from the active index in 9/9 target trials, while
prompt constraint left retrieval unchanged and still produced 7/9 target
marker leaks. These observations support the use of separate metrics, not a
claim of model forgetting.

Future work should use independently authored and larger evaluations,
repeated seeds, confidence intervals, adversarial paraphrases, manual
semantic review, and interventions that address model parameters or provide a
formal unlearning guarantee. These are proposed extensions, not results of
the current experiment.

## References

[1] Y. Cao and J. Yang, “Towards Making Systems Forget with Machine
Unlearning,” 2015 IEEE Symposium on Security and Privacy Workshops, 2015.
DOI: 10.1109/SPW.2015.13. **[VERIFY REFERENCE: confirm author list, exact
title, venue, year, page data, and IEEE formatting from the authoritative
record.]**

[2] P. Lewis *et al.*, “Retrieval-Augmented Generation for Knowledge-Intensive
NLP Tasks,” 2020. Available: https://arxiv.org/abs/2005.11401.
**[VERIFY REFERENCE: confirm author list, publication venue/year, page data,
and archival identifier before submission.]**
