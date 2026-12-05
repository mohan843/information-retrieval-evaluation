# Information Retrieval Evaluation

A dependency-free information-retrieval evaluation toolkit that measures the quality of ranked search results against relevance judgments. It implements Precision@k, Recall@k, Mean Average Precision, Mean Reciprocal Rank, and NDCG@k from first principles.

## Overview

Search and RAG systems need more than qualitative examples: they need repeatable measurements of ranking quality. This project reads a small judgment file, groups results by query, and reports standard metrics that capture different aspects of retrieval effectiveness.

## Problem statement

Given ranked documents for several queries and binary relevance labels, quantify whether relevant documents appear early, whether the system finds enough relevant documents, and how well the ranking compares with an ideal ordering.

## Features

- Precision@k and Recall@k for top-k coverage.
- Average Precision and mean Average Precision across queries.
- Reciprocal Rank and mean Reciprocal Rank.
- Binary NDCG@k with ideal ranking normalization.
- CSV input, deterministic sorting, CLI output, and unit tests.
- No external packages or network access required.

## Technology stack

- Python 3.10+
- Information retrieval and search evaluation
- Ranking metrics: Precision, Recall, AP, MRR, NDCG
- Python `csv`, `math`, and `argparse`
- Standard library only

## Installation

```bash
git clone https://github.com/mohan843/information-retrieval-evaluation.git
cd information-retrieval-evaluation
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain one row per retrieved document with these columns:

```csv
query,rank,doc_id,relevant
python basics,1,doc-101,yes
python basics,2,doc-104,no
```

`relevant` accepts `yes`, `true`, or `1` as a positive judgment. Each query's rows are sorted by numeric rank.

## Execution

```bash
python retrieval_eval.py data/ranking_results.csv --k 5
```

## Sample output

```text
Evaluated at k=5
  precision@k: 0.4667
  recall@k: 0.8889
  map: 0.7241
  mrr: 0.8333
  ndcg@k: 0.7814
```

The exact values are derived from the included ranking judgments and may change if the data or cutoff changes.

## Testing

```bash
python -m unittest discover -s tests -v
```

## Metric intuition

Precision@k asks what share of the first k results are relevant. Recall@k asks what share of all known relevant documents were retrieved. Average Precision rewards relevant results appearing early and is averaged over queries for MAP. MRR focuses on the first relevant result. NDCG discounts lower-ranked results and normalizes against an ideal ranking.

## Limitations and responsible use

The included judgments are small and binary, so they are educational rather than production benchmarks. Real evaluations should use representative queries, carefully reviewed judgments, multiple annotators where feasible, and confidence intervals or significance tests when comparing systems. Metrics do not capture fairness, usefulness, freshness, or harmful retrieval content by themselves.

## Future improvements

- Add graded relevance labels and graded NDCG.
- Support trec-style run and qrels formats.
- Add bootstrap confidence intervals and paired significance tests.
- Provide per-query metric tables and error analysis.
- Add adapters for evaluating local lexical, dense, or hybrid retrievers.
