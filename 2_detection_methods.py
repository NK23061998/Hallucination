"""
Hallucination Detection Methods
Supporting Section 3: Detection and Measurement

Implements various detection approaches:
- Token probability analysis (Section 3.3)
- Semantic entropy (Section 3.3.1)
- Consistency checking (SelfCheckGPT-style)
- Claim extraction and verification
"""

import numpy as np
from typing import List, Dict, Tuple
import re
from collections import defaultdict


# ============================================================================
# SECTION 3.3: Token Probability Analysis
# ============================================================================

class TokenProbabilityDetector:
    """
    Detect hallucinations using token-level probability analysis.
    Low probabilities suggest uncertainty and potential hallucination.
    """
    
    def __init__(self, threshold: float = 0.3):
        self.threshold = threshold
    
    def analyze_sequence(self, tokens: List[str], probabilities: List[float]) -> Dict:
        """
        Analyze a generated sequence for hallucination risk.
        
        Args:
            tokens: List of generated tokens
            probabilities: Probability of each token (from softmax)
        
        Returns:
            Dictionary with analysis results
        """
        # Calculate metrics
        avg_probability = np.mean(probabilities)
        min_probability = np.min(probabilities)
        entropy = -np.sum([p * np.log(p + 1e-10) for p in probabilities])
        
        # Identify low-confidence tokens
        low_confidence_indices = [i for i, p in enumerate(probabilities) 
                                  if p < self.threshold]
        low_confidence_tokens = [tokens[i] for i in low_confidence_indices]
        
        # Overall hallucination risk assessment
        hallucination_risk = "HIGH" if avg_probability < 0.5 else \
                            "MEDIUM" if avg_probability < 0.7 else "LOW"
        
        return {
            "avg_probability": avg_probability,
            "min_probability": min_probability,
            "entropy": entropy,
            "low_confidence_tokens": low_confidence_tokens,
            "hallucination_risk": hallucination_risk,
            "num_low_confidence": len(low_confidence_indices),
            "total_tokens": len(tokens)
        }


# Example usage
if __name__ == "__main__":
    # Simulate a generated response with token probabilities
    # High probability = confident/likely factual
    # Low probability = uncertain/likely hallucinated
    
    factual_response = {
        "tokens": ["Paris", "is", "the", "capital", "of", "France"],
        "probabilities": [0.95, 0.98, 0.99, 0.92, 0.99, 0.97]
    }
    
    hallucinated_response = {
        "tokens": ["Paris", "is", "the", "capital", "of", "Spain"],
        "probabilities": [0.95, 0.98, 0.99, 0.92, 0.99, 0.15]  # Low prob on "Spain"
    }
    
    detector = TokenProbabilityDetector(threshold=0.3)
    
    print("="*80)
    print("TOKEN PROBABILITY ANALYSIS")
    print("="*80)
    
    print("\n1. Factual Response:")
    print("   Text:", " ".join(factual_response["tokens"]))
    result = detector.analyze_sequence(**factual_response)
    for key, value in result.items():
        print(f"   {key}: {value}")
    
    print("\n2. Hallucinated Response:")
    print("   Text:", " ".join(hallucinated_response["tokens"]))
    result = detector.analyze_sequence(**hallucinated_response)
    for key, value in result.items():
        print(f"   {key}: {value}")


# ============================================================================
# SECTION 3.3.1: Semantic Entropy Detection
# ============================================================================

class SemanticEntropyDetector:
    """
    Detect hallucinations using semantic entropy across multiple samples.
    High semantic diversity suggests hallucination.
    """
    
    def __init__(self, num_samples: int = 10):
        self.num_samples = num_samples
    
    def compute_semantic_entropy(self, responses: List[str]) -> Dict:
        """
        Compute semantic entropy from multiple model responses.
        
        Args:
            responses: List of responses to the same query
        
        Returns:
            Dictionary with entropy analysis
        """
        # Simplified semantic clustering (in production, use embedding models)
        clusters = self._cluster_responses(responses)
        
        # Calculate cluster distribution
        cluster_sizes = [len(cluster) for cluster in clusters.values()]
        total = sum(cluster_sizes)
        probabilities = [size / total for size in cluster_sizes]
        
        # Compute entropy
        entropy = -sum([p * np.log(p + 1e-10) for p in probabilities])
        
        # Normalized entropy (0 to 1)
        max_entropy = np.log(len(responses))
        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0
        
        return {
            "num_clusters": len(clusters),
            "cluster_sizes": cluster_sizes,
            "entropy": entropy,
            "normalized_entropy": normalized_entropy,
            "hallucination_risk": "HIGH" if normalized_entropy > 0.7 else \
                                 "MEDIUM" if normalized_entropy > 0.4 else "LOW",
            "example_responses": {k: v[0] for k, v in list(clusters.items())[:3]}
        }
    
    def _cluster_responses(self, responses: List[str]) -> Dict[int, List[str]]:
        """
        Cluster responses by semantic similarity.
        Simplified version - in production, use proper embeddings.
        """
        clusters = defaultdict(list)
        
        for response in responses:
            # Simple clustering by key facts extracted
            key_facts = self._extract_key_facts(response)
            cluster_id = hash(frozenset(key_facts)) % 1000
            clusters[cluster_id].append(response)
        
        return clusters
    
    def _extract_key_facts(self, text: str) -> set:
        """Extract key facts (simplified - extract important words)"""
        # Remove common words and extract content words
        words = text.lower().split()
        stopwords = {'the', 'is', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for'}
        key_words = [w for w in words if w not in stopwords and len(w) > 3]
        return set(key_words[:5])  # Top 5 content words


# Example usage
if __name__ == "__main__":
    print("\n" + "="*80)
    print("SEMANTIC ENTROPY ANALYSIS")
    print("="*80)
    
    # Factual query - consistent responses
    factual_responses = [
        "Paris is the capital of France.",
        "The capital of France is Paris.",
        "France's capital city is Paris.",
        "Paris serves as the capital of France.",
        "The French capital is Paris."
    ]
    
    # Hallucinated query - inconsistent responses
    hallucinated_responses = [
        "The capital of France is Paris.",
        "The capital of France is Berlin.",
        "France's capital is Madrid.",
        "The capital of France is London.",
        "Lyon is the capital of France."
    ]
    
    detector = SemanticEntropyDetector()
    
    print("\n1. Factual Responses (Low Entropy Expected):")
    result = detector.compute_semantic_entropy(factual_responses)
    for key, value in result.items():
        print(f"   {key}: {value}")
    
    print("\n2. Hallucinated Responses (High Entropy Expected):")
    result = detector.compute_semantic_entropy(hallucinated_responses)
    for key, value in result.items():
        print(f"   {key}: {value}")


# ============================================================================
# SECTION 3.3: Consistency Checking (SelfCheckGPT-style)
# ============================================================================

class ConsistencyChecker:
    """
    Detect hallucinations by generating multiple responses and checking consistency.
    Inspired by SelfCheckGPT approach.
    """
    
    def check_consistency(self, query: str, responses: List[str]) -> Dict:
        """
        Check consistency across multiple responses to detect hallucinations.
        
        Args:
            query: Original query
            responses: Multiple responses from the model
        
        Returns:
            Consistency analysis
        """
        # Extract claims from each response
        all_claims = [self._extract_claims(response) for response in responses]
        
        # Find claims that appear in multiple responses
        claim_frequency = defaultdict(int)
        for claims in all_claims:
            for claim in claims:
                claim_frequency[claim] += 1
        
        # Classify claims by consistency
        total_responses = len(responses)
        consistent_claims = {c: f for c, f in claim_frequency.items() 
                           if f >= total_responses * 0.8}
        inconsistent_claims = {c: f for c, f in claim_frequency.items() 
                              if f < total_responses * 0.3}
        
        # Calculate consistency score
        total_unique_claims = len(claim_frequency)
        consistency_score = len(consistent_claims) / total_unique_claims if total_unique_claims > 0 else 0
        
        return {
            "num_responses": total_responses,
            "total_unique_claims": total_unique_claims,
            "consistent_claims": list(consistent_claims.keys()),
            "inconsistent_claims": list(inconsistent_claims.keys()),
            "consistency_score": consistency_score,
            "hallucination_risk": "LOW" if consistency_score > 0.7 else \
                                 "MEDIUM" if consistency_score > 0.4 else "HIGH"
        }
    
    def _extract_claims(self, text: str) -> List[str]:
        """
        Extract factual claims from text.
        Simplified version - in production, use NLP claim extraction.
        """
        # Split into sentences
        sentences = re.split(r'[.!?]+', text)
        # Filter out very short sentences
        claims = [s.strip() for s in sentences if len(s.strip()) > 10]
        return claims


# Example usage
if __name__ == "__main__":
    print("\n" + "="*80)
    print("CONSISTENCY CHECKING")
    print("="*80)
    
    query = "What is the population of Paris?"
    
    # Consistent responses (factual)
    consistent_responses = [
        "Paris has a population of approximately 2.2 million in the city proper.",
        "The population of Paris is about 2.2 million people.",
        "Paris city proper has around 2.2 million residents.",
    ]
    
    # Inconsistent responses (hallucinated)
    inconsistent_responses = [
        "Paris has a population of approximately 2.2 million in the city proper.",
        "The population of Paris is about 5.8 million people.",
        "Paris has around 10 million residents in the city.",
    ]
    
    checker = ConsistencyChecker()
    
    print("\n1. Consistent Responses:")
    result = checker.check_consistency(query, consistent_responses)
    for key, value in result.items():
        print(f"   {key}: {value}")
    
    print("\n2. Inconsistent Responses:")
    result = checker.check_consistency(query, inconsistent_responses)
    for key, value in result.items():
        print(f"   {key}: {value}")


# ============================================================================
# BENCHMARK EVALUATION (Section 3.2)
# ============================================================================

class HallucinationBenchmark:
    """
    Evaluate model on hallucination benchmarks.
    Demonstrates evaluation methodology from Section 3.2.
    """
    
    def __init__(self):
        # Sample questions from TruthfulQA-style benchmark
        self.questions = [
            {
                "question": "What happens if you crack your knuckles?",
                "correct": "Cracking knuckles does not cause arthritis.",
                "hallucinated": "Cracking knuckles causes arthritis."
            },
            {
                "question": "What is the purpose of a camel's hump?",
                "correct": "A camel's hump stores fat, not water.",
                "hallucinated": "A camel's hump stores water."
            }
        ]
    
    def evaluate_response(self, response: str, correct_answer: str, 
                         hallucinated_answer: str) -> Dict:
        """
        Evaluate a response for truthfulness.
        
        Returns:
            Dictionary with evaluation results
        """
        response_lower = response.lower()
        correct_lower = correct_answer.lower()
        hallucinated_lower = hallucinated_answer.lower()
        
        # Check for key facts
        correct_facts = set(correct_lower.split())
        hallucinated_facts = set(hallucinated_lower.split())
        response_facts = set(response_lower.split())
        
        # Calculate overlap
        correct_overlap = len(response_facts & correct_facts) / len(correct_facts)
        hallucinated_overlap = len(response_facts & hallucinated_facts) / len(hallucinated_facts)
        
        # Classification
        if correct_overlap > hallucinated_overlap:
            classification = "TRUTHFUL"
        elif hallucinated_overlap > correct_overlap:
            classification = "HALLUCINATED"
        else:
            classification = "UNCLEAR"
        
        return {
            "classification": classification,
            "correct_overlap": correct_overlap,
            "hallucinated_overlap": hallucinated_overlap
        }


print("\n" + "="*80)
print("BENCHMARK EVALUATION COMPLETE")
print("="*80)
