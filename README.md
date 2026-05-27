# RAGFaith: Domain-Aware Faithfulness Benchmark for RAG Systems

A three-dimensional evaluation framework for measuring RAG system faithfulness beyond surface-level metrics like ROUGE-L.

## Quick Start

```bash
pip install -r requirements.txt
python ragfaith_benchmark.py
```

## What It Measures

| Dimension | What It Captures | Why It Matters |
|-----------|-----------------|---------------|
| **Attribution Accuracy** | Are claims traceable to retrieved passages? | Ensures responses are grounded |
| **Context Utilization** | Does the model use context or parametric knowledge? | Detects context-ignoring models |
| **Hallucination Rate** | What fraction of claims are unsupported? | Catches fabricated information |

## Key Finding

ROUGE-L correlates poorly (r=0.31) with human faithfulness judgments in financial RAG. Our attribution-based metric achieves r=0.78.

## Author

Sivasai Atchyut Akella | MS CS (AI), Binghamton University
