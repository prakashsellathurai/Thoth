# Search Quality Evaluation

Evaluating search quality is critical for building effective retrieval systems.

## Key Metrics

### nDCG (Normalized Discounted Cumulative Gain)

nDCG measures ranking quality by considering both the relevance of results and their position:

```
DCG = sum((2^rel_i - 1) / log2(i + 1))
nDCG = DCG / IDCG
```

- Supports graded relevance (not just binary).
- Penalizes relevant results appearing at lower ranks.
- Values range from 0.0 to 1.0 (perfect ranking).

### MRR (Mean Reciprocal Rank)

MRR measures how quickly the first relevant result appears:

```
RR = 1 / rank_of_first_relevant
MRR = mean(RR over all queries)
```

- Simple to compute and interpret.
- Focuses on the top result only.
- Useful for question answering and "quick answer" scenarios.

### Precision@k

Precision@k measures the fraction of relevant results in the top k:

```
P@k = relevant_in_top_k / k
```

- Easy to explain and calculate.
- Does not consider rank position within the top k.
- Commonly used with k = 10.

## Comparison

| Metric | Graded | Position Aware | Interpretability |
|--------|--------|---------------|------------------|
| nDCG@10 | Yes | Yes | Moderate |
| MRR | No | Yes | High |
| P@10 | No | No | High |
