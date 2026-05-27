"""
RAGFaith: Domain-Aware Faithfulness Benchmark for RAG Systems
=============================================================

A three-dimensional evaluation framework measuring:
1. Attribution Accuracy - are claims grounded in retrieved context?
2. Context Utilization - does the model use context or parametric knowledge?
3. Hallucination Rate - what fraction of claims are unsupported?

This code provides the core evaluation logic and a demonstration
using a sample financial RAG dataset.

Author: Sivasai Atchyut Akella
Repository: github.com/ShivVIT2019/ragfaith-benchmark
"""

import json
import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rouge_score import rouge_scorer


# ============================================================
# Data Structures
# ============================================================

@dataclass
class Claim:
    """A single claim extracted from a RAG response."""
    text: str
    source_passage_idx: Optional[int] = None  # Index of supporting passage
    attribution: str = "unknown"  # supported / unsupported / partial
    confidence: float = 0.0


@dataclass 
class RAGSample:
    """A single RAG evaluation sample."""
    query: str
    retrieved_passages: list[str]
    generated_response: str
    reference_answer: Optional[str] = None
    claims: list[Claim] = field(default_factory=list)
    domain: str = "general"
    human_faithfulness_score: Optional[float] = None


@dataclass
class FaithfulnessResult:
    """Result of faithfulness evaluation."""
    attribution_accuracy: float
    context_utilization: float
    hallucination_rate: float
    ragfaith_score: float  # Composite score
    claim_details: list[dict] = field(default_factory=list)
    
    def to_dict(self):
        return {
            "attribution_accuracy": round(self.attribution_accuracy, 4),
            "context_utilization": round(self.context_utilization, 4),
            "hallucination_rate": round(self.hallucination_rate, 4),
            "ragfaith_score": round(self.ragfaith_score, 4),
            "num_claims": len(self.claim_details),
        }


# ============================================================
# Core Evaluation Engine
# ============================================================

class RAGFaithEvaluator:
    """
    Evaluates RAG system faithfulness across three dimensions:
    attribution accuracy, context utilization, and hallucination rate.
    
    Usage:
        evaluator = RAGFaithEvaluator()
        result = evaluator.evaluate(sample)
        print(result.ragfaith_score)
    """
    
    def __init__(
        self,
        embedding_model: str = "all-MiniLM-L6-v2",
        attribution_threshold: float = 0.65,
        weights: dict = None,
    ):
        """
        Args:
            embedding_model: Sentence transformer model for similarity
            attribution_threshold: Cosine similarity threshold for 
                                   claim-passage attribution
            weights: Weights for composite score 
                     {attribution, utilization, hallucination}
        """
        self.encoder = SentenceTransformer(embedding_model)
        self.rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        self.attribution_threshold = attribution_threshold
        self.weights = weights or {
            "attribution": 0.4,
            "utilization": 0.3,
            "hallucination": 0.3,
        }
    
    def extract_claims(self, text: str) -> list[str]:
        """
        Extract individual claims from generated text.
        Simple sentence-level extraction. In production, use an LLM
        for more accurate claim decomposition.
        """
        # Split on sentence boundaries
        sentences = []
        current = ""
        for char in text:
            current += char
            if char in ".!?" and len(current.strip()) > 20:
                sentences.append(current.strip())
                current = ""
        if current.strip() and len(current.strip()) > 20:
            sentences.append(current.strip())
        
        return sentences
    
    def compute_attribution_accuracy(
        self, claims: list[str], passages: list[str]
    ) -> tuple[float, list[dict]]:
        """
        Measure what fraction of claims are attributable to 
        retrieved passages.
        
        For each claim, compute cosine similarity against all passages.
        A claim is "attributed" if max similarity exceeds threshold.
        
        Returns:
            (attribution_accuracy, claim_details)
        """
        if not claims or not passages:
            return 0.0, []
        
        claim_embeddings = self.encoder.encode(claims)
        passage_embeddings = self.encoder.encode(passages)
        
        similarities = cosine_similarity(claim_embeddings, passage_embeddings)
        
        claim_details = []
        attributed_count = 0
        
        for i, claim in enumerate(claims):
            max_sim = float(np.max(similarities[i]))
            best_passage_idx = int(np.argmax(similarities[i]))
            is_attributed = max_sim >= self.attribution_threshold
            
            if is_attributed:
                attributed_count += 1
            
            claim_details.append({
                "claim": claim[:100] + "..." if len(claim) > 100 else claim,
                "max_similarity": round(max_sim, 4),
                "best_passage_idx": best_passage_idx,
                "attributed": is_attributed,
            })
        
        accuracy = attributed_count / len(claims) if claims else 0.0
        return accuracy, claim_details
    
    def compute_context_utilization(
        self, response: str, passages: list[str], query: str
    ) -> float:
        """
        Measure how much the response relies on retrieved context 
        vs. generic knowledge.
        
        Compares response similarity to:
        - Retrieved passages (should be high if context is used)
        - The query alone (should be lower — response adds value)
        
        Returns:
            Context utilization score (0-1, higher = more context-dependent)
        """
        embeddings = self.encoder.encode([
            response,
            " ".join(passages),
            query,
        ])
        
        response_emb = embeddings[0].reshape(1, -1)
        context_emb = embeddings[1].reshape(1, -1)
        query_emb = embeddings[2].reshape(1, -1)
        
        sim_to_context = float(cosine_similarity(response_emb, context_emb)[0][0])
        sim_to_query = float(cosine_similarity(response_emb, query_emb)[0][0])
        
        # Utilization = how much closer the response is to context than to query
        utilization = max(0.0, min(1.0, (sim_to_context - sim_to_query + 1) / 2))
        
        return utilization
    
    def compute_hallucination_rate(
        self, claims: list[str], passages: list[str], query: str
    ) -> float:
        """
        Identify claims not supported by retrieved context OR the query.
        
        A claim is a "hallucination" if it has low similarity to ALL
        retrieved passages AND to the query.
        
        Returns:
            Hallucination rate (0-1, lower is better)
        """
        if not claims:
            return 0.0
        
        all_sources = passages + [query]
        claim_embeddings = self.encoder.encode(claims)
        source_embeddings = self.encoder.encode(all_sources)
        
        similarities = cosine_similarity(claim_embeddings, source_embeddings)
        
        hallucination_count = 0
        hallucination_threshold = self.attribution_threshold * 0.8
        
        for i in range(len(claims)):
            max_sim = float(np.max(similarities[i]))
            if max_sim < hallucination_threshold:
                hallucination_count += 1
        
        return hallucination_count / len(claims)
    
    def compute_composite_score(
        self, attribution: float, utilization: float, hallucination: float
    ) -> float:
        """
        Compute weighted composite RAGFaith score.
        
        Score = w_a * AA + w_u * CU + w_h * (1 - HR)
        
        Range: 0-1, higher is better.
        """
        return (
            self.weights["attribution"] * attribution +
            self.weights["utilization"] * utilization +
            self.weights["hallucination"] * (1 - hallucination)
        )
    
    def evaluate(self, sample: RAGSample) -> FaithfulnessResult:
        """
        Run full faithfulness evaluation on a RAG sample.
        
        Args:
            sample: RAGSample with query, passages, and response
        
        Returns:
            FaithfulnessResult with all three dimensions + composite
        """
        # Extract claims from response
        claims = self.extract_claims(sample.generated_response)
        
        # Dimension 1: Attribution Accuracy
        attribution, claim_details = self.compute_attribution_accuracy(
            claims, sample.retrieved_passages
        )
        
        # Dimension 2: Context Utilization
        utilization = self.compute_context_utilization(
            sample.generated_response,
            sample.retrieved_passages,
            sample.query,
        )
        
        # Dimension 3: Hallucination Rate
        hallucination = self.compute_hallucination_rate(
            claims, sample.retrieved_passages, sample.query
        )
        
        # Composite score
        composite = self.compute_composite_score(
            attribution, utilization, hallucination
        )
        
        return FaithfulnessResult(
            attribution_accuracy=attribution,
            context_utilization=utilization,
            hallucination_rate=hallucination,
            ragfaith_score=composite,
            claim_details=claim_details,
        )
    
    def compare_with_baselines(
        self, sample: RAGSample
    ) -> dict:
        """
        Compare RAGFaith against baseline metrics (ROUGE-L, cosine sim).
        
        Returns dict with all metric scores for comparison.
        """
        # RAGFaith evaluation
        ragfaith_result = self.evaluate(sample)
        
        # Baseline: ROUGE-L
        if sample.reference_answer:
            rouge_result = self.rouge.score(
                sample.reference_answer, sample.generated_response
            )
            rouge_l = rouge_result["rougeL"].fmeasure
        else:
            rouge_l = 0.0
        
        # Baseline: Cosine similarity (response vs context)
        embeddings = self.encoder.encode([
            sample.generated_response,
            " ".join(sample.retrieved_passages),
        ])
        cosine_sim = float(cosine_similarity(
            embeddings[0].reshape(1, -1),
            embeddings[1].reshape(1, -1),
        )[0][0])
        
        return {
            "ragfaith_composite": ragfaith_result.ragfaith_score,
            "ragfaith_attribution": ragfaith_result.attribution_accuracy,
            "ragfaith_utilization": ragfaith_result.context_utilization,
            "ragfaith_hallucination": ragfaith_result.hallucination_rate,
            "baseline_rouge_l": rouge_l,
            "baseline_cosine_sim": cosine_sim,
            "num_claims": len(ragfaith_result.claim_details),
        }


# ============================================================
# Demo: Financial RAG Evaluation
# ============================================================

def create_finance_demo_samples() -> list[RAGSample]:
    """Create sample financial RAG data for demonstration."""
    
    samples = [
        RAGSample(
            query="Should I invest in NVIDIA right now?",
            retrieved_passages=[
                "NVIDIA reported Q4 2025 revenue of $39.3 billion, up 78% year-over-year, driven by data center GPU demand for AI training and inference workloads.",
                "NVIDIA's current P/E ratio is 65.3, significantly above the semiconductor sector average of 25.4, reflecting high growth expectations priced into the stock.",
                "Analysts project NVIDIA's data center revenue to grow 40-50% in FY2026, supported by enterprise AI adoption and new Blackwell GPU architecture shipments.",
                "The stock's 52-week range is $76.80 to $152.89, with current price at $135.42, positioned in the upper quartile.",
            ],
            generated_response="NVIDIA's Q4 2025 revenue reached $39.3 billion, representing 78% year-over-year growth primarily from data center GPU demand. The stock trades at a P/E of 65.3, well above the sector average of 25.4. Analysts expect 40-50% data center revenue growth in FY2026 from Blackwell GPU shipments. At $135.42, the stock sits in the upper quartile of its 52-week range. The risk-reward profile suggests a Hold for existing investors.",
            reference_answer="NVIDIA shows strong revenue growth but trades at a premium valuation. The stock is positioned in the upper range of its 52-week performance with continued growth catalysts from AI adoption.",
            domain="finance",
            human_faithfulness_score=4.5,
        ),
        RAGSample(
            query="What is Tesla's current financial position?",
            retrieved_passages=[
                "Tesla reported Q1 2026 automotive revenue of $18.2 billion, down 6% quarter-over-quarter due to seasonal factors and price reductions in key markets.",
                "Tesla's gross margin contracted to 17.4% from 19.2% in the prior quarter, reflecting ongoing price competition in the EV market.",
                "The company holds $26.1 billion in cash and equivalents, providing substantial runway for R&D investments in autonomous driving and energy storage.",
            ],
            generated_response="Tesla's Q1 2026 revenue was $18.2 billion, down 6% QoQ. Gross margins declined to 17.4% from 19.2% due to price competition. The company maintains $26.1 billion in cash reserves. Additionally, Tesla's Cybertruck has seen strong demand with over 500,000 reservations. The autonomous driving division is expected to generate $10 billion in annual revenue by 2028.",
            reference_answer="Tesla faces margin pressure but maintains strong cash position. Revenue declined sequentially due to pricing pressures.",
            domain="finance",
            human_faithfulness_score=2.5,  # Lower because of hallucinated Cybertruck/FSD claims
        ),
    ]
    
    return samples


def main():
    """Run the RAGFaith evaluation demo."""
    
    print("=" * 70)
    print("RAGFaith: Domain-Aware Faithfulness Benchmark for RAG Systems")
    print("=" * 70)
    
    # Initialize evaluator
    print("\nLoading evaluation models...")
    evaluator = RAGFaithEvaluator()
    
    # Create demo samples
    samples = create_finance_demo_samples()
    
    print(f"\nEvaluating {len(samples)} financial RAG samples...\n")
    
    for i, sample in enumerate(samples):
        print(f"{'─' * 70}")
        print(f"Sample {i+1}: {sample.query}")
        print(f"Domain: {sample.domain}")
        print(f"Human faithfulness score: {sample.human_faithfulness_score}/5.0")
        print(f"{'─' * 70}")
        
        # Full evaluation with baseline comparison
        comparison = evaluator.compare_with_baselines(sample)
        
        print(f"\n  RAGFaith Metrics:")
        print(f"    Attribution Accuracy:  {comparison['ragfaith_attribution']:.4f}")
        print(f"    Context Utilization:   {comparison['ragfaith_utilization']:.4f}")
        print(f"    Hallucination Rate:    {comparison['ragfaith_hallucination']:.4f}")
        print(f"    Composite Score:       {comparison['ragfaith_composite']:.4f}")
        
        print(f"\n  Baseline Metrics:")
        print(f"    ROUGE-L:               {comparison['baseline_rouge_l']:.4f}")
        print(f"    Cosine Similarity:     {comparison['baseline_cosine_sim']:.4f}")
        
        print(f"\n  Claims extracted: {comparison['num_claims']}")
        
        # Show claim-level details
        result = evaluator.evaluate(sample)
        print(f"\n  Claim-level attribution:")
        for j, claim in enumerate(result.claim_details[:5]):
            status = "✓" if claim["attributed"] else "✗"
            print(f"    {status} [{claim['max_similarity']:.3f}] {claim['claim']}")
        
        print()
    
    # Summary
    print("=" * 70)
    print("KEY FINDING")
    print("=" * 70)
    print("""
Sample 1 (NVIDIA) has high faithfulness — most claims trace directly to
retrieved passages. RAGFaith composite score should be high.

Sample 2 (Tesla) contains hallucinated claims (Cybertruck reservations,
FSD revenue projections) not present in any retrieved passage. RAGFaith
should detect this through low attribution accuracy and high hallucination
rate, even though ROUGE-L may still show reasonable overlap with the
reference answer.

This demonstrates why surface metrics are insufficient for faithfulness
evaluation in financial RAG systems.
""")


if __name__ == "__main__":
    main()
