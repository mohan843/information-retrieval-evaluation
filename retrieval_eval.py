"""Evaluate ranked search results with standard information-retrieval metrics."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Iterable


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    return sum(doc in relevant for doc in retrieved[:k]) / k


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return sum(doc in relevant for doc in retrieved[:k]) / len(relevant)


def average_precision(retrieved: list[str], relevant: set[str]) -> float:
    if not relevant:
        return 0.0
    hits, score, seen = 0, 0.0, set()
    for rank, doc in enumerate(retrieved, 1):
        if doc in relevant and doc not in seen:
            seen.add(doc); hits += 1
            score += hits / rank
    return score / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for rank, doc in enumerate(retrieved, 1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if k <= 0:
        raise ValueError("k must be positive")
    def dcg(items: Iterable[str]) -> float:
        return sum((1.0 if doc in relevant else 0.0) / math.log2(rank + 2) for rank, doc in enumerate(items))
    import math
    actual = dcg(retrieved[:k])
    ideal = dcg(list(relevant)[: min(k, len(relevant))])
    return actual / ideal if ideal else 0.0


def evaluate(rows: list[dict[str, str]], k: int = 5) -> dict[str, float]:
    if not rows:
        raise ValueError("evaluation set cannot be empty")
    grouped: dict[str, tuple[list[str], set[str]]] = {}
    for row in rows:
        query = row["query"]
        grouped.setdefault(query, ([], set()))
        grouped[query][0].append(row["doc_id"])
        if row["relevant"].strip().lower() in {"1", "true", "yes"}:
            grouped[query][1].add(row["doc_id"])
    metrics = {name: 0.0 for name in ("precision@k", "recall@k", "map", "mrr", "ndcg@k")}
    for retrieved, relevant in grouped.values():
        metrics["precision@k"] += precision_at_k(retrieved, relevant, k)
        metrics["recall@k"] += recall_at_k(retrieved, relevant, k)
        metrics["map"] += average_precision(retrieved, relevant)
        metrics["mrr"] += reciprocal_rank(retrieved, relevant)
        metrics["ndcg@k"] += ndcg_at_k(retrieved, relevant, k)
    return {name: value / len(grouped) for name, value in metrics.items()}


def load_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"query", "rank", "doc_id", "relevant"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError("CSV must contain query, rank, doc_id, and relevant columns")
    rows.sort(key=lambda row: (row["query"], int(row["rank"])))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--k", type=int, default=5)
    args = parser.parse_args()
    metrics = evaluate(load_csv(args.input), args.k)
    print(f"Evaluated at k={args.k}")
    for name, value in metrics.items():
        print(f"  {name}: {value:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
