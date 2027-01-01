"""Check model reuse, manual algorithms and retrieval without real inference."""

import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from experiments import embeddings_demo as demo
from src.config import MODEL_NAME
from src.embeddings import get_model
from src.vector_search import generate_embeddings, search_chunks


class LearningTests(unittest.TestCase):
    def test_cosine_and_normalization(self):
        vector = np.array([3, 4])
        np.testing.assert_allclose(demo.normalize_vector(vector), [0.6, 0.8])
        self.assertAlmostEqual(demo.cosine_similarity(vector, -vector), -1)
        self.assertAlmostEqual(demo.cosine_similarity(vector, [4, -3]), 0)
        normalized = demo.normalize_vector(vector)
        scores = demo.calculate_similarity_scores(normalized, np.eye(2))
        np.testing.assert_allclose(scores, [0.6, 0.8])

    def test_zero_vectors(self):
        with self.assertRaises(ValueError):
            demo.normalize_vector(np.zeros(2))
        with self.assertRaises(ValueError):
            demo.cosine_similarity(np.ones(2), np.zeros(2))

    def test_top_k_implementations(self):
        scores = np.array([-0.2, 0.1, -0.5, 0.8])
        for k in (1, 2, 4, 8):
            np.testing.assert_array_equal(
                demo.get_top_k_indices(scores, k), demo.get_top_k_optimized(scores, k)
            )
        self.assertEqual(demo.get_top_k_optimized(np.array([])).size, 0)
        with self.assertRaises(ValueError):
            demo.retrieve_top_k_chunks([], scores)


class SearchTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            {"content": "x", "chunk_id": "a"},
            {"content": "y", "chunk_id": "b"},
            {"content": "z", "chunk_id": "c"},
        ]
        self.model = Mock(max_seq_length=6)
        self.model.tokenizer.side_effect = lambda text, **kw: {
            "input_ids": range(len(text) + 2)
        }
        vectors = {"x": [1, 0], "y": [0, 1], "z": [-1, 0], "xy": [0.6, 0.8]}
        self.model.encode.side_effect = lambda texts, **kw: [vectors[t] for t in texts]

    def test_lazy_model_reuse_and_device(self):
        self.addCleanup(get_model.cache_clear)
        for available, device in ((False, "cpu"), (True, "cuda")):
            get_model.cache_clear()
            torch = Mock()
            torch.cuda.is_available.return_value = available
            package = Mock()
            packages = {"torch": torch, "sentence_transformers": package}
            with patch.dict(sys.modules, packages):
                self.assertIs(get_model(), get_model())
                package.SentenceTransformer.assert_called_once_with(
                    MODEL_NAME, device=device
                )

    def test_batch_alignment(self):
        matrix = generate_embeddings(self.chunks, self.model, 2)
        self.model.encode.assert_called_once_with(
            ["x", "y", "z"], batch_size=2, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=True,
        )
        self.assertEqual(matrix.dtype, np.float32)
        np.testing.assert_array_equal(matrix, [[1, 0], [0, 1], [-1, 0]])

    def test_scores_belong_to_query(self):
        matrix = generate_embeddings(self.chunks, self.model)
        results = search_chunks("xy", self.chunks, matrix, self.model, k=10)
        self.assertEqual([r["chunk_id"] for r in results], ["b", "a", "c"])
        scores = [r["similarity_score"] for r in results]
        np.testing.assert_allclose(scores, [0.8, 0.6, -0.6])
        other = search_chunks("z", self.chunks, matrix, self.model, k=1)
        self.assertEqual(other, [{**self.chunks[2], "similarity_score": 1.0}])
        self.assertAlmostEqual(results[2]["similarity_score"], -0.6)
        self.assertTrue(all("similarity_score" not in c for c in self.chunks))

    def test_ties_use_source_order(self):
        matrix = np.array([[0, 1], [0, 1], [1, 0]])
        results = search_chunks("x", self.chunks, matrix, self.model, 2)
        self.assertEqual([c["chunk_id"] for c in results], ["c", "a"])

    def test_invalid_queries_and_empty_inputs(self):
        matrix = np.eye(3)
        self.assertEqual(search_chunks("x", [], np.empty((0, 2)), self.model), [])
        invalid = [(" ", 1), ("too long", 1), ("x", 0), ("x", True), ("x", 1.5)]
        for question, k in invalid:
            with self.assertRaises(ValueError):
                search_chunks(question, self.chunks, matrix, self.model, k)
        self.model.encode.assert_not_called()

    def test_invalid_embedding_inputs(self):
        for batch in (0, -1, True, 0.5):
            with self.assertRaises(ValueError):
                generate_embeddings(self.chunks, self.model, batch)
        with self.assertRaises(ValueError):
            generate_embeddings([], self.model)
        with self.assertRaisesRegex(ValueError, "long has 7 tokens"):
            generate_embeddings([{"chunk_id": "long", "content": "12345"}], self.model)
        self.model.encode.assert_not_called()

    def test_invalid_model_output(self):
        self.model.encode.side_effect = None
        for invalid in (np.eye(2), np.ones(3), np.zeros((3, 2)), np.ones((3, 2)),
                        np.full((3, 2), np.nan), np.full((3, 2), np.inf)):
            self.model.encode.return_value = invalid
            with self.assertRaises(ValueError):
                generate_embeddings(self.chunks, self.model)

    def test_matrix_must_match_rows_dimensions_and_norms(self):
        for invalid in (np.eye(2), np.eye(3), np.zeros((3, 2)), np.full((3, 2), np.nan)):
            with self.assertRaises(ValueError):
                search_chunks("x", self.chunks, invalid, self.model)
