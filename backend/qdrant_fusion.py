from collections import defaultdict
from typing import Any

from llama_index.core.vector_stores import VectorStoreQueryResult


def reciprocal_rank_fusion(
    dense_result: VectorStoreQueryResult,
    sparse_result: VectorStoreQueryResult,
    top_k: int = 3,
    k: int = 60,
    **_: Any,
) -> VectorStoreQueryResult:
    """Merge dense and sparse rankings using reciprocal rank fusion."""
    ranked_results = defaultdict(lambda: {"score": 0.0, "node": None})

    for result in (dense_result, sparse_result):
        if not result.nodes:
            continue
        for rank, node in enumerate(result.nodes, start=1):
            entry = ranked_results[node.node_id]
            entry["score"] += 1 / (k + rank)
            entry["node"] = node

    fused = sorted(
        ranked_results.values(),
        key=lambda entry: entry["score"],
        reverse=True,
    )[:top_k]

    return VectorStoreQueryResult(
        nodes=[entry["node"] for entry in fused],
        similarities=[entry["score"] for entry in fused],
        ids=[entry["node"].node_id for entry in fused],
    )