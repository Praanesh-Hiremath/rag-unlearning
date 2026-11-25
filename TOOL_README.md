# RAG Deletion Tool

This small Streamlit demo loads text into an in-memory retrieval index, answers
questions from retrieved chunks, and can remove a document or chunks matching a
phrase. Each deletion writes a JSON receipt with hashes and retrieval checks.

**This is retrieval-layer deletion only. Model weights are unchanged; logs,
caches and original files are not deleted.**

## Install

From the repository root, activate the project virtual environment and install
the tool requirements:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements_tool.txt
```

The first app run may download `all-MiniLM-L6-v2` and the selected FLAN-T5 model
from Hugging Face if they are not already cached. The small generator is the
default selection. `flan-t5-large` needs substantially more memory.

## Run

```powershell
streamlit run rag_delete_tool.py
```

Run the model-free logic self-test:

```powershell
python rag_delete_tool.py --selftest
```

Run the real-model smoke test (requires the model files to be cached):

```powershell
python tools/smoke_test.py
```

## Three-minute demo

1. Start the app and leave the generator set to `google/flan-t5-small`.
2. Click **Load 3 sample documents** in the sidebar.
3. In **Ask**, ask: `What is the access code for the Orion archive?`
   Confirm the answer includes `ZX-4471-KR`.
4. In **Delete**, choose `orion.txt`, confirm deletion, and click **Delete
   document**. The success message and receipt show the rebuilt-index check.
5. Return to **Ask** and repeat the question. The grounding guard should display
   the unavailable-information refusal.
6. To demonstrate phrase deletion, add or load the sample documents again,
   enter `ZX-4471-KR` in **Delete information by phrase**, inspect the matching
   chunk, confirm, and click **Delete matching chunks**. The receipt stores a
   hash of the request rather than the pasted phrase.
7. Open **Receipts** to inspect the JSON deletion record.

Receipts establish what this demo removed from its current retrieval index and
whether its verification probe still retrieved a deleted chunk. They do not
establish erasure from model weights, process logs, caches, uploaded source
files, or any other external copy.
