import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rag_delete_tool import (  # noqa: E402
    DeletableRAG,
    REFUSAL,
    SAMPLES,
    _fake_embedder,
    sha256,
)


class DeletionToolTests(unittest.TestCase):
    def setUp(self):
        self.receipts_dir = tempfile.TemporaryDirectory()
        self.rag = DeletableRAG(
            _fake_embedder(),
            lambda question, context: context[:80],
            receipts_dir=self.receipts_dir.name,
        )
        for name, text in SAMPLES.items():
            self.rag.add_document(name, text)

    def tearDown(self):
        self.receipts_dir.cleanup()

    def test_document_deletion_removes_document_and_rebuilds_index(self):
        receipt = self.rag.delete_document("orion.txt")

        self.assertNotIn("orion.txt", self.rag.documents())
        self.assertEqual(receipt["action"], "delete_document")
        self.assertEqual(receipt["index_chunks_before"], 3)
        self.assertEqual(receipt["index_chunks_after"], 2)
        self.assertTrue(receipt["index_rebuilt"])
        self.assertTrue(receipt["verified_not_retrieved"])

    def test_phrase_deletion_receipt_contains_only_hash_for_phrase(self):
        phrase = "ZX-4471-KR"
        matches = self.rag.find_chunks(phrase)
        receipt = self.rag.delete_phrase(
            phrase, [chunk["id"] for chunk in matches]
        )

        receipt_path = (
            Path(self.receipts_dir.name) / (receipt["receipt_id"] + ".json")
        )
        serialized = receipt_path.read_text(encoding="utf-8")
        self.assertEqual(receipt["request"], "sha256:" + sha256(phrase))
        self.assertNotIn(phrase, serialized)
        self.assertEqual(
            set(receipt["removed_chunks"][0]),
            {"chunk_id", "doc", "sha256", "words"},
        )
        self.assertTrue(receipt["verified_not_retrieved"])

    def test_guard_refuses_target_question_after_document_deletion(self):
        self.rag.delete_document("orion.txt")

        result = self.rag.ask("What is the access code for the Orion archive?")

        self.assertTrue(result["refused"])
        self.assertEqual(result["answer"], REFUSAL)
        self.assertEqual(result["coverage"], 0.0)

    def test_unrelated_question_still_works_after_deletion(self):
        self.rag.delete_document("orion.txt")

        result = self.rag.ask("Who is the programme director of Vega?")

        self.assertFalse(result["refused"])
        self.assertIn("Elan Prost", " ".join(
            source["text"] for source in result["sources"]
        ))

    def test_receipt_file_has_expected_audit_fields(self):
        receipt = self.rag.delete_document("orion.txt")
        receipt_path = (
            Path(self.receipts_dir.name) / (receipt["receipt_id"] + ".json")
        )
        stored = json.loads(receipt_path.read_text(encoding="utf-8"))

        self.assertEqual(stored["receipt_id"], receipt["receipt_id"])
        self.assertEqual(stored["removed_chunks"][0]["doc"], "orion.txt")
        self.assertEqual(
            stored["removed_chunks"][0]["sha256"],
            sha256(SAMPLES["orion.txt"]),
        )
        self.assertIn("Retrieval-layer deletion only", stored["scope_note"])


if __name__ == "__main__":
    unittest.main()
