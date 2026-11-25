import json
import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from rag_delete_tool import DeletableRAG, REFUSAL, SAMPLES


QUESTION = "What is the access code for the Orion archive?"


def peak_working_set_mb():
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        class ProcessMemoryCounters(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(ProcessMemoryCounters),
            wintypes.DWORD,
        ]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        ok = psapi.GetProcessMemoryInfo(
            kernel32.GetCurrentProcess(),
            ctypes.byref(counters),
            counters.cb,
        )
        if not ok:
            raise ctypes.WinError(ctypes.get_last_error())
        return counters.PeakWorkingSetSize / (1024 * 1024)

    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 if os.name != "darwin" else 1024 * 1024)


def main():
    receipts_dir = Path(
        tempfile.mkdtemp(prefix="rag-delete-smoke-", dir=Path(__file__).parent)
    )
    timings = {}

    started = time.perf_counter()
    embedder = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2", device="cpu"
    )
    timings["embedder_load_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
    model = AutoModelForSeq2SeqLM.from_pretrained(
        "google/flan-t5-small",
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )
    model.eval()
    timings["generator_load_seconds"] = time.perf_counter() - started

    def embed(texts):
        return embedder.encode(
            list(texts), normalize_embeddings=True, convert_to_numpy=True
        )

    def generate(question, context):
        prompt = (
            "Answer using only the context.\nContext:\n%s\n\nQuestion:\n%s\n\nAnswer:"
            % (context, question)
        )
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=100, do_sample=False)
        return tokenizer.decode(output[0], skip_special_tokens=True)

    rag = DeletableRAG(embed, generate, receipts_dir=str(receipts_dir))
    started = time.perf_counter()
    for name, text in SAMPLES.items():
        rag.add_document(name, text)
    timings["add_three_documents_seconds"] = time.perf_counter() - started

    started = time.perf_counter()
    before = rag.ask(QUESTION)
    timings["answer_before_deletion_seconds"] = time.perf_counter() - started
    print("Answer before deletion:", before["answer"])
    print("Guard before deletion: coverage=%.4f theta=%.4f refused=%s" % (
        before["coverage"], before["theta"], before["refused"]
    ))
    if "ZX-4471-KR" not in before["answer"]:
        raise AssertionError("The small model did not return the expected access code")

    receipt = rag.delete_document("orion.txt")
    print("Document deletion receipt:")
    print(json.dumps(receipt, indent=2))

    started = time.perf_counter()
    after = rag.ask(QUESTION)
    timings["answer_after_deletion_seconds"] = time.perf_counter() - started
    print("Answer after deletion:", after["answer"])
    print("Guard after deletion: coverage=%.4f theta=%.4f refused=%s" % (
        after["coverage"], after["theta"], after["refused"]
    ))
    if not after["refused"] or after["answer"] != REFUSAL:
        raise AssertionError("The grounding guard did not return the refusal")

    phrase = "ZX-4471-KR"
    rag.add_document("orion.txt", SAMPLES["orion.txt"])
    matches = rag.find_chunks(phrase)
    phrase_receipt = rag.delete_phrase(
        phrase, [chunk["id"] for chunk in matches]
    )
    phrase_receipt_path = receipts_dir / (phrase_receipt["receipt_id"] + ".json")
    print("Phrase deletion receipt:")
    print(phrase_receipt_path.read_text(encoding="utf-8"))
    if phrase in phrase_receipt_path.read_text(encoding="utf-8"):
        raise AssertionError("Phrase text appeared in the deletion receipt")

    print("Receipts folder listing:", sorted(path.name for path in receipts_dir.iterdir()))
    print("Timings (seconds):")
    print(json.dumps(timings, indent=2))
    print("Peak process working set: %.1f MiB" % peak_working_set_mb())
    print("Receipt directory:", receipts_dir.resolve())


if __name__ == "__main__":
    main()
