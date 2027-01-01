"""Check chunk coverage independently of the downloaded embedding model."""

import hashlib
import unittest
from unittest.mock import Mock

from experiments.requests_demo import find_chunk_end_linear
from src.chunker import chunk_by_lines, chunk_repository, chunk_text, find_chunk_end
from src.embeddings import analyze_chunk_tokens, count_tokens
from src.token_chunker import chunk_by_tokens, chunk_repository_by_tokens


def tokenizer(text, **kwargs):
    """One token per character plus two special tokens."""
    return {"input_ids": range(len(text) + 2)}


class WindowTests(unittest.TestCase):
    def test_character_overlap_and_tail(self):
        self.assertEqual(chunk_text("abcdefg", 4, 1), ["abcd", "defg"])
        self.assertEqual(chunk_text("abcde", 3), ["abc", "de"])
        self.assertEqual(chunk_text("", 3), [])

    def test_line_metadata(self):
        self.assertEqual(chunk_by_lines("  a\r\n\tb\nc", 2, 1), [
            {"start_line": 1, "end_line": 2, "content": "  a\r\n\tb\n"},
            {"start_line": 2, "end_line": 3, "content": "\tb\nc"},
        ])

    def test_invalid_windows(self):
        for func in (chunk_text, chunk_by_lines):
            for size, overlap in ((0, 0), (2, -1), (2, 2), (True, 0), (3, 1.5)):
                with self.subTest(func=func, size=size, overlap=overlap):
                    with self.assertRaises(ValueError):
                        func("abc", size, overlap)


class TokenTests(unittest.TestCase):
    def test_untruncated_measurement(self):
        spy = Mock(side_effect=tokenizer)
        self.assertEqual(count_tokens("x" * 300, spy), 302)
        spy.assert_called_once_with(
            "x" * 300, truncation=False, add_special_tokens=True, verbose=False
        )

    def test_boundary_matches_linear_scan(self):
        lines = ["abc\n", "\n", "  \n", "\tb\n", "0123456789\n", "end"]
        for start in range(len(lines) + 1):
            for limit in range(2, 32):
                end = find_chunk_end_linear(lines, start, tokenizer, limit)
                self.assertEqual(find_chunk_end(lines, start, tokenizer, limit), end)

    def test_long_range_uses_fewer_probes(self):
        spy = Mock(side_effect=tokenizer)
        self.assertEqual(find_chunk_end(["\n"] * 500, 0, spy, 256), 254)
        self.assertLess(spy.call_count, 20)

    def test_overlap_shrinks_to_allow_new_lines(self):
        text = "a\nb\nc\ndddd\ne\n"
        chunks = chunk_by_tokens(text, tokenizer, 8, overlap_lines=99)
        self.assertEqual([c["content"] for c in chunks], ["a\nb\nc\n", "dddd\n", "e\n"])
        self.assertEqual([(c["start_line"], c["end_line"]) for c in chunks],
                         [(1, 3), (4, 4), (5, 5)])

    def test_overlap_never_emits_only_old_lines(self):
        text = "a\nb\nc\nd\ne\n"
        chunks = chunk_by_tokens(text, tokenizer, 8, overlap_lines=1)
        self.assertEqual([c["content"] for c in chunks], ["a\nb\nc\n", "c\nd\ne\n"])
        self.assertEqual(chunk_by_tokens("", tokenizer, 8), [])

    def test_fragment_reconstruction_and_line_numbers(self):
        for line in ("    α + β " * 10, "x" * 150):
            text = "one\n" + line + "\r\nthree\n"
            chunks = chunk_by_tokens(text, tokenizer, 10)
            self.assertEqual("".join(c["content"] for c in chunks), text)
            self.assertEqual(chunks[0]["start_line"], 1)
            self.assertEqual(chunks[-1]["start_line"], 3)
            for index, chunk in enumerate(chunks[1:-1]):
                self.assertEqual(chunk["part_index"], index)
                self.assertEqual((chunk["start_line"], chunk["end_line"]), (2, 2))
                self.assertLessEqual(count_tokens(chunk["content"], tokenizer), 10)

    def test_invalid_budgets_and_start(self):
        for budget, overlap in ((0, 0), (2, 0), (True, 0), (10, -1), (10, 0.5)):
            with self.assertRaises(ValueError):
                chunk_by_tokens("x", tokenizer, budget, overlap)
        for start in (-1, 2):
            with self.assertRaises(ValueError):
                find_chunk_end(["x"], start, tokenizer, 10)

    def test_ids_hashes_and_nonblank_sources(self):
        files = [
            {"file_path": name, "extension": ".py", "content": text}
            for name, text in (("A.py", "a\r\nb\n"), ("B.py", "a\r\n"), ("c.py", "  "))
        ]
        records = chunk_repository_by_tokens(files, "Owner", "Repo", tokenizer, 5, 0)
        self.assertEqual(records, chunk_repository(files, "Owner", "Repo", 1, 0))
        self.assertEqual([c["chunk_id"] for c in records], [
            "owner/repo/A.py#0", "owner/repo/A.py#1", "owner/repo/B.py#0",
        ])
        for record in records:
            expected = hashlib.sha256(record["content"].encode()).hexdigest()
            self.assertEqual(record["content_hash"], expected)

    def test_statistics(self):
        self.assertEqual(analyze_chunk_tokens([], tokenizer, 4)["avg_tokens"], 0)
        chunks = [{"content": "ab", "chunk_id": "a"},
                  {"content": "xyz", "chunk_id": "b"}]
        stats = analyze_chunk_tokens(chunks, tokenizer, 4)
        self.assertEqual(stats["total_tokens"], 9)
        self.assertEqual(stats["oversized_percentage"], 50)
        expected = [{"chunk_id": "b", "token_count": 5}]
        self.assertEqual(stats["oversized_chunks"], expected)
