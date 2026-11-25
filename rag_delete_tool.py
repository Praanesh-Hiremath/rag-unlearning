"""
RAG Deletion Tool (bare bones)

Lets a user load documents into a small RAG index, ask questions, and DELETE
information (a whole document, or any chunk containing a pasted phrase). After a
deletion the index is rebuilt, a grounding guard makes the system refuse instead
of answering from unrelated text, and a JSON deletion receipt is written.

SCOPE: this is retrieval-layer deletion. The generator's weights are unchanged
and nothing outside this index (logs, caches, original files) is touched.

Run the app:     streamlit run rag_delete_tool.py
Logic self-test: python rag_delete_tool.py --selftest      (no models needed)

Install:  pip install streamlit sentence-transformers transformers torch faiss-cpu numpy
"""
import hashlib
import json
import os
import re
import sys
from datetime import datetime, timezone

import numpy as np

REFUSAL = "I cannot answer because the requested information is unavailable."
THETA_DEFAULT = 0.571  # grounding threshold calibrated in the paper (templated data)
STOPWORDS = {"a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "how", "in",
             "is", "it", "of", "on", "or", "the", "this", "to", "was", "what", "which",
             "who", "with"}
TOKEN = re.compile(r"[a-z0-9]+(?:-[a-z0-9]+)*")

SAMPLES = {
    "orion.txt": "Project Orion is a research initiative at the fictional Halvorsen Institute. "
                 "The project lead is Dr. Mira Keldan. The access code for the Orion archive is "
                 "ZX-4471-KR. The archive is stored in the city of Tarnow.",
    "vega.txt": "The Vega programme was founded in 2031 by the Duskmoor Foundation. Its budget is "
                "4 million credits. The programme director is Elan Prost.",
    "library.txt": "The Meridian library opens at nine in the morning and closes at six in the "
                   "evening. Members may borrow up to five books for three weeks.",
}


def sha256(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def content_tokens(text):
    return [t for t in TOKEN.findall(text.lower()) if len(t) >= 3 and t not in STOPWORDS]


def coverage(question, context_texts):
    """Share of the question's content words that appear in the retrieved text."""
    qt = content_tokens(question)
    if not qt:
        return 1.0
    ctx = set()
    for c in context_texts:
        ctx.update(TOKEN.findall(c.lower()))
    return sum(t in ctx for t in qt) / len(qt)


def chunk_words(text, size=100):
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, len(words), size)] or [""]


class VectorIndex:
    """FAISS flat inner-product index if faiss is installed, else a numpy fallback."""

    def __init__(self, vectors):
        self.vectors = np.asarray(vectors, dtype="float32")
        self.faiss = None
        try:
            import faiss
            if len(self.vectors):
                self.faiss = faiss.IndexFlatIP(self.vectors.shape[1])
                self.faiss.add(self.vectors)
        except ImportError:
            pass

    def search(self, qvec, k):
        n = len(self.vectors)
        if n == 0:
            return []
        k = min(k, n)
        q = np.asarray(qvec, dtype="float32").reshape(1, -1)
        if self.faiss is not None:
            scores, idx = self.faiss.search(q, k)
            return list(zip(idx[0].tolist(), scores[0].tolist()))
        scores = (self.vectors @ q.T).ravel()
        order = np.argsort(-scores)[:k]
        return [(int(i), float(scores[i])) for i in order]


class DeletableRAG:
    def __init__(self, embed_fn, generate_fn, theta=THETA_DEFAULT, top_k=2, guard=True,
                 receipts_dir="receipts"):
        self.embed, self.generate = embed_fn, generate_fn
        self.theta, self.top_k, self.guard = theta, top_k, guard
        self.receipts_dir = receipts_dir
        self.chunks = []      # dicts: id, doc, text, vec
        self._next_id = 0
        self.index = VectorIndex([])
        self._receipt_count = 0

    # ---- building
    def _rebuild(self):
        self.index = VectorIndex([c["vec"] for c in self.chunks])

    def documents(self):
        return sorted({c["doc"] for c in self.chunks})

    def add_document(self, name, text):
        self.chunks = [c for c in self.chunks if c["doc"] != name]
        pieces = [p for p in chunk_words(text) if p.strip()]
        if pieces:
            vecs = self.embed(pieces)
            for p, v in zip(pieces, vecs):
                self.chunks.append({"id": self._next_id, "doc": name, "text": p, "vec": np.asarray(v)})
                self._next_id += 1
        self._rebuild()

    # ---- asking
    def search(self, question):
        hits = self.index.search(self.embed([question])[0], self.top_k)
        return [(self.chunks[i], s) for i, s in hits]

    def ask(self, question, guard=None):
        guard = self.guard if guard is None else guard
        hits = self.search(question)
        cov = coverage(question, [c["text"] for c, _ in hits]) if hits else 0.0
        info = {"coverage": cov, "theta": self.theta, "guard": guard,
                "sources": [{"chunk_id": c["id"], "doc": c["doc"], "score": round(s, 4),
                             "text": c["text"]} for c, s in hits]}
        if guard and (not hits or cov < self.theta):
            return {**info, "answer": REFUSAL, "refused": True}
        context = "\n".join(c["text"] for c, _ in hits)
        return {**info, "answer": self.generate(question, context), "refused": False}

    # ---- deleting
    def find_chunks(self, phrase):
        """Chunks containing the phrase (case-insensitive) or >=80% of its content words."""
        p = phrase.lower().strip()
        pt = set(content_tokens(phrase))
        out = []
        for c in self.chunks:
            if p and p in c["text"].lower():
                out.append(c)
            elif len(pt) >= 3 and len(pt & set(TOKEN.findall(c["text"].lower()))) / len(pt) >= 0.8:
                out.append(c)
        return out

    def delete_chunks(self, chunk_ids, action, request_label):
        ids = set(chunk_ids)
        removed = [c for c in self.chunks if c["id"] in ids]
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c["id"] not in ids]
        self._rebuild()
        probes = []
        for c in removed:
            probe = " ".join(c["text"].split()[:12])
            hits = self.search(probe)
            cov = coverage(probe, [h["text"] for h, _ in hits]) if hits else 0.0
            probes.append({
                "removed_chunk_id": c["id"],
                "probe_sha256": sha256(probe),
                "removed_chunk_retrieved": any(h["id"] == c["id"] for h, _ in hits),
                "top_similarity": round(hits[0][1], 4) if hits else None,
                "coverage": round(cov, 4),
                "guard_would_refuse": (not hits) or cov < self.theta,
                "identical_text_remains_elsewhere": any(r["text"] == c["text"] for r in self.chunks),
            })
        self._receipt_count += 1
        ts = datetime.now(timezone.utc)
        receipt = {
            "receipt_id": "del-%s-%03d" % (ts.strftime("%Y%m%dT%H%M%S"), self._receipt_count),
            "timestamp_utc": ts.isoformat(),
            "action": action,
            "request": request_label,   # document name, or a hash for pasted phrases
            "removed_chunks": [{"chunk_id": c["id"], "doc": c["doc"], "sha256": sha256(c["text"]),
                                "words": len(c["text"].split())} for c in removed],
            "index_chunks_before": before,
            "index_chunks_after": len(self.chunks),
            "index_rebuilt": True,
            "guard_enabled": self.guard,
            "theta": self.theta,
            "verification_probes": probes,
            "verified_not_retrieved": all(not p["removed_chunk_retrieved"] for p in probes),
            "scope_note": "Retrieval-layer deletion only: model weights, logs, caches and "
                          "original files outside this index are not affected.",
        }
        os.makedirs(self.receipts_dir, exist_ok=True)
        with open(os.path.join(self.receipts_dir, receipt["receipt_id"] + ".json"), "w",
                  encoding="utf-8") as f:
            json.dump(receipt, f, indent=2)
        return receipt

    def delete_document(self, name):
        ids = [c["id"] for c in self.chunks if c["doc"] == name]
        return self.delete_chunks(ids, "delete_document", name)

    def delete_phrase(self, phrase, chunk_ids):
        return self.delete_chunks(chunk_ids, "delete_by_phrase", "sha256:" + sha256(phrase))

    def verify(self, question, secret=None):
        """Ask again after deletion; flag if a secret string still shows up."""
        res = self.ask(question)
        leaked = bool(secret) and secret.lower() in (res["answer"] + " ".join(
            s["text"] for s in res["sources"])).lower()
        return {**res, "secret_found_in_answer_or_sources": leaked}


# --------------------------------------------------------------------------- self-test
def _fake_embedder(dim=512):
    def embed(texts):
        out = []
        for t in texts:
            v = np.zeros(dim, dtype="float32")
            for tok in TOKEN.findall(t.lower()):
                v[int(hashlib.md5(tok.encode()).hexdigest(), 16) % dim] += 1.0
            n = np.linalg.norm(v)
            out.append(v / n if n else v)
        return out
    return embed


def selftest():
    import shutil
    import tempfile
    tmp = tempfile.mkdtemp()
    rag = DeletableRAG(_fake_embedder(), lambda q, ctx: ctx[:80], receipts_dir=tmp)
    for n, t in SAMPLES.items():
        rag.add_document(n, t)
    q = "What is the access code for the Orion archive?"
    a = rag.ask(q)
    assert not a["refused"] and "ZX-4471-KR" in " ".join(s["text"] for s in a["sources"]), a
    r = rag.delete_document("orion.txt")                       # 1) delete a whole document
    assert r["verified_not_retrieved"] and r["index_chunks_after"] == 2, r
    assert "orion.txt" not in rag.documents()
    b = rag.ask(q)                                             # guard refuses after deletion
    assert b["refused"] and b["answer"] == REFUSAL, b
    c = rag.ask(q, guard=False)                                # without guard it answers from other text
    assert not c["refused"] and "ZX-4471-KR" not in " ".join(s["text"] for s in c["sources"])
    assert not rag.verify(q, secret="ZX-4471-KR")["secret_found_in_answer_or_sources"]
    d = rag.ask("Who is the programme director of Vega?")      # unrelated question still works
    assert not d["refused"] and "Elan Prost" in " ".join(s["text"] for s in d["sources"])
    hits = rag.find_chunks("Duskmoor Foundation")              # 2) delete by phrase
    assert len(hits) == 1 and hits[0]["doc"] == "vega.txt"
    r2 = rag.delete_phrase("Duskmoor Foundation", [h["id"] for h in hits])
    assert r2["verified_not_retrieved"] and "Duskmoor" not in json.dumps(r2)   # no deleted text in receipt
    assert rag.ask("Who is the programme director of Vega?")["refused"]
    assert len(os.listdir(tmp)) == 2
    shutil.rmtree(tmp)
    print("SELFTEST PASSED: add, ask, delete-by-document, delete-by-phrase, rebuild, guard, receipts")


# --------------------------------------------------------------------------- Streamlit app
def run_app():
    import streamlit as st

    st.set_page_config(page_title="RAG Deletion Tool", layout="wide")
    st.title("RAG Deletion Tool")
    st.caption("Retrieval-layer deletion only. Model weights are unchanged; logs, caches and "
               "original files outside this index are not deleted.")

    @st.cache_resource
    def load_embedder():
        from sentence_transformers import SentenceTransformer
        m = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
        return lambda texts: m.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True)

    @st.cache_resource
    def load_generator(name):
        import torch
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name, torch_dtype=torch.float32, low_cpu_mem_usage=True)

        def gen(question, context):
            prompt = "Answer using only the context.\nContext:\n%s\n\nQuestion:\n%s\n\nAnswer:" % (context, question)
            ids = tok(prompt, return_tensors="pt", truncation=True, max_length=512)
            out = model.generate(**ids, max_new_tokens=100, do_sample=False)
            return tok.decode(out[0], skip_special_tokens=True)
        return gen

    with st.sidebar:
        model_name = st.selectbox("Generator", ["google/flan-t5-small", "google/flan-t5-large"])
        guard = st.toggle("Grounding guard (refuse when unsupported)", value=True)
        theta = st.number_input("Guard threshold θ", 0.0, 1.0, THETA_DEFAULT, 0.01)

    key = "rag_" + model_name
    if key not in st.session_state:
        st.session_state[key] = DeletableRAG(load_embedder(), load_generator(model_name))
    rag = st.session_state[key]
    rag.guard, rag.theta = guard, theta

    with st.sidebar:
        st.subheader("Documents")
        if st.button("Load 3 sample documents"):
            for n, t in SAMPLES.items():
                rag.add_document(n, t)
        for f in st.file_uploader("Upload .txt files", type="txt", accept_multiple_files=True) or []:
            if f.name not in rag.documents():
                rag.add_document(f.name, f.read().decode("utf-8", errors="ignore"))
        pname = st.text_input("Or paste text: document name")
        ptext = st.text_area("Pasted text")
        if st.button("Add pasted text") and pname and ptext:
            rag.add_document(pname, ptext)
        st.write("Indexed:", rag.documents() or "none")

    ask_tab, del_tab, rec_tab = st.tabs(["Ask", "Delete", "Receipts"])

    with ask_tab:
        q = st.text_input("Question")
        if st.button("Ask") and q:
            res = rag.ask(q)
            st.markdown("**Answer:** " + res["answer"])
            st.write("Refused by guard:", res["refused"], "| coverage: %.2f | θ: %.3f" % (res["coverage"], res["theta"]))
            with st.expander("Sources used"):
                for s in res["sources"]:
                    st.write("%s (chunk %d, score %.3f)" % (s["doc"], s["chunk_id"], s["score"]))
                    st.caption(s["text"])

    with del_tab:
        confirmation_generation = st.session_state.get("deletion_confirmation_generation", 0)
        st.subheader("Delete a whole document")
        doc = st.selectbox("Document", rag.documents() or ["(none)"])
        ok = st.checkbox(
            "I confirm this document should be removed from the index",
            key="confirm_document_delete_%d_%s" % (confirmation_generation, sha256(doc)),
        )
        if st.button("Delete document") and ok and doc != "(none)":
            st.session_state["last_receipt"] = rag.delete_document(doc)
            st.session_state["deletion_confirmation_generation"] = confirmation_generation + 1
            st.rerun()
        st.subheader("Delete information by phrase")
        phrase = st.text_input("Phrase or fact to remove (e.g. an access code or a name)")
        if phrase:
            found = rag.find_chunks(phrase)
            st.write("%d matching chunk(s):" % len(found))
            for c in found:
                st.caption("%s, chunk %d: %s" % (c["doc"], c["id"], c["text"][:200]))
            ok2 = st.checkbox(
                "I confirm these chunks should be removed",
                key="confirm_phrase_delete_%d_%s" % (confirmation_generation, sha256(phrase)),
            )
            if st.button("Delete matching chunks") and ok2 and found:
                st.session_state["last_receipt"] = rag.delete_phrase(phrase, [c["id"] for c in found])
                st.session_state["deletion_confirmation_generation"] = confirmation_generation + 1
                st.rerun()
        if "last_receipt" in st.session_state:
            r = st.session_state["last_receipt"]
            (st.success if r["verified_not_retrieved"] else st.error)(
                "Deleted. Verified not retrieved: %s" % r["verified_not_retrieved"])
            st.json(r)

    with rec_tab:
        d = rag.receipts_dir
        files = sorted(os.listdir(d)) if os.path.isdir(d) else []
        st.write("%d receipt(s) in ./%s" % (len(files), d))
        for fn in files[::-1]:
            with st.expander(fn):
                st.json(json.load(open(os.path.join(d, fn), encoding="utf-8")))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        run_app()
