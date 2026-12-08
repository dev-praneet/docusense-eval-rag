import unittest

from llama_index.core.schema import TextNode
from llama_index.core.vector_stores.types import VectorStoreQueryResult

from qdrant_fusion import reciprocal_rank_fusion


class ReciprocalRankFusionTests(unittest.TestCase):
    def setUp(self):
        self.first_node = TextNode(id_="chunk-first", text="First chunk")
        self.shared_node = TextNode(id_="chunk-shared", text="Shared chunk")
        self.dense_result = VectorStoreQueryResult(
            nodes=[self.first_node, self.shared_node],
            similarities=[0.9, 0.8],
            ids=[self.first_node.node_id, self.shared_node.node_id],
        )
        self.sparse_result = VectorStoreQueryResult(
            nodes=[self.shared_node],
            similarities=[5.0],
            ids=[self.shared_node.node_id],
        )

    def test_shared_chunk_ranks_first(self):
        result = reciprocal_rank_fusion(self.dense_result, self.sparse_result)

        self.assertEqual(result.ids, ["chunk-shared", "chunk-first"])
        self.assertAlmostEqual(result.similarities[0], 1 / 62 + 1 / 61)

    def test_top_k_limits_results(self):
        result = reciprocal_rank_fusion(
            self.dense_result, self.sparse_result, top_k=1
        )

        self.assertEqual(result.ids, ["chunk-shared"])
        self.assertEqual(len(result.nodes), 1)


if __name__ == "__main__":
    unittest.main()