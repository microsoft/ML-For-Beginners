"""Unit tests for the R37-T002 lexical retrieval test double."""

import unittest

from example import FIXTURE_DOCUMENTS, retrieve_doc_ids, retrieve_documents


class TestLexicalRetriever(unittest.TestCase):
    """Covers normal, boundary, and invalid cases for lexical retrieval."""

    def test_normal_query_ranks_exact_overlap_before_partial_overlap(self) -> None:
        hits = retrieve_documents("red apple", FIXTURE_DOCUMENTS)
        self.assertEqual([h.doc_id for h in hits], ["A", "B"])
        self.assertEqual(hits[0].overlap_score, 2)
        self.assertEqual(hits[1].overlap_score, 1)

    def test_boundary_tie_breaking_uses_ascending_doc_id(self) -> None:
        self.assertEqual(retrieve_doc_ids("apple", FIXTURE_DOCUMENTS), ["A", "B"])

    def test_boundary_case_and_whitespace_normalization(self) -> None:
        self.assertEqual(retrieve_doc_ids("  RED   Apple  apple ", FIXTURE_DOCUMENTS), ["A", "B"])

    def test_boundary_zero_overlap_returns_empty_list(self) -> None:
        self.assertEqual(retrieve_doc_ids("ocean", FIXTURE_DOCUMENTS), [])

    def test_invalid_empty_and_whitespace_queries_return_empty_list(self) -> None:
        self.assertEqual(retrieve_doc_ids("", FIXTURE_DOCUMENTS), [])
        self.assertEqual(retrieve_doc_ids("   \t\n ", FIXTURE_DOCUMENTS), [])

    def test_invalid_non_string_query_raises_type_error(self) -> None:
        with self.assertRaises(TypeError):
            retrieve_doc_ids(None, FIXTURE_DOCUMENTS)  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
