"""
Post-hoc Fact Checking and Verification
Supporting Section 4.2: Post-hoc Fact-Checking and Verification

Implements:
- Claim extraction from generated text
- Evidence retrieval
- Natural Language Inference (NLI) verification
- Response revision
"""

import re
from typing import List, Dict, Tuple
from enum import Enum


class VerificationLabel(Enum):
    """NLI verification labels"""
    SUPPORTED = "supported"
    REFUTED = "refuted"
    NOT_ENOUGH_INFO = "not_enough_info"


# ============================================================================
# STAGE 1: Claim Extraction
# ============================================================================

class ClaimExtractor:
    """
    Extract atomic factual claims from generated text.
    Each claim should be independently verifiable.
    """
    
    def extract_claims(self, text: str) -> List[Dict]:
        """
        Extract claims from text.
        
        Returns:
            List of dictionaries containing claim info
        """
        claims = []
        
        # Split into sentences
        sentences = self._split_sentences(text)
        
        for sentence in sentences:
            # Extract atomic facts from each sentence
            atomic_claims = self._decompose_sentence(sentence)
            claims.extend(atomic_claims)
        
        return claims
    
    def _split_sentences(self, text: str) -> List[str]:
        """Split text into sentences"""
        # Simple sentence splitting
        sentences = re.split(r'[.!?]+', text)
        return [s.strip() for s in sentences if s.strip()]
    
    def _decompose_sentence(self, sentence: str) -> List[Dict]:
        """
        Decompose a complex sentence into atomic claims.
        
        Example: "Albert Einstein, born in Germany in 1879, won the Nobel Prize."
        Becomes:
        - "Albert Einstein was born in Germany"
        - "Albert Einstein was born in 1879"
        - "Albert Einstein won the Nobel Prize"
        """
        claims = []
        
        # For demonstration, treat each sentence as one claim
        # In production, use dependency parsing to extract sub-claims
        if len(sentence) > 10:  # Filter very short fragments
            claims.append({
                "claim_id": len(claims),
                "text": sentence,
                "original_sentence": sentence,
                "claim_type": self._classify_claim_type(sentence)
            })
        
        return claims
    
    def _classify_claim_type(self, claim: str) -> str:
        """Classify the type of claim"""
        claim_lower = claim.lower()
        
        if any(word in claim_lower for word in ['born', 'died', 'founded', 'invented']):
            return "biographical"
        elif any(word in claim_lower for word in ['capital', 'located', 'population']):
            return "geographical"
        elif any(word in claim_lower for word in ['discovered', 'theory', 'equation']):
            return "scientific"
        else:
            return "general"


# ============================================================================
# STAGE 2: Evidence Retrieval
# ============================================================================

class EvidenceRetriever:
    """
    Retrieve evidence for claims from knowledge base.
    """
    
    def __init__(self):
        # Simulated knowledge base (in production, use real DB/API)
        self.knowledge_base = {
            "Albert Einstein": [
                "Albert Einstein was born in Ulm, Germany on March 14, 1879.",
                "Einstein won the Nobel Prize in Physics in 1921 for the photoelectric effect.",
                "Einstein developed the theory of relativity.",
                "Einstein died in Princeton, New Jersey in 1955."
            ],
            "Paris": [
                "Paris is the capital and largest city of France.",
                "Paris has a population of approximately 2.2 million in the city proper.",
                "Paris is located in northern France on the Seine River.",
                "The Eiffel Tower was completed in Paris in 1889."
            ],
            "Python": [
                "Python is a high-level programming language.",
                "Python was created by Guido van Rossum.",
                "Python emphasizes code readability with significant whitespace.",
            ]
        }
    
    def retrieve_evidence(self, claim: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Retrieve relevant evidence for a claim.
        
        Returns:
            List of (evidence, relevance_score) tuples
        """
        evidence_scores = []
        
        # Search knowledge base
        for entity, facts in self.knowledge_base.items():
            if entity.lower() in claim.lower():
                for fact in facts:
                    score = self._calculate_relevance(claim, fact)
                    evidence_scores.append((fact, score))
        
        # Sort by relevance and return top_k
        evidence_scores.sort(key=lambda x: x[1], reverse=True)
        return evidence_scores[:top_k]
    
    def _calculate_relevance(self, claim: str, evidence: str) -> float:
        """
        Calculate relevance score between claim and evidence.
        Simplified - in production, use embedding similarity.
        """
        claim_words = set(claim.lower().split())
        evidence_words = set(evidence.lower().split())
        
        # Jaccard similarity
        intersection = claim_words & evidence_words
        union = claim_words | evidence_words
        
        return len(intersection) / len(union) if union else 0.0


# ============================================================================
# STAGE 3: Natural Language Inference (NLI) Verification
# ============================================================================

class NLIVerifier:
    """
    Verify claims against evidence using Natural Language Inference.
    """
    
    def verify_claim(self, claim: str, evidence: str) -> Dict:
        """
        Verify a claim against evidence.
        
        Returns:
            Dictionary with verification result
        """
        # Simplified NLI (in production, use trained NLI model like RoBERTa)
        label, confidence = self._simple_nli(claim, evidence)
        
        return {
            "claim": claim,
            "evidence": evidence,
            "label": label.value,
            "confidence": confidence,
            "explanation": self._generate_explanation(claim, evidence, label)
        }
    
    def _simple_nli(self, claim: str, evidence: str) -> Tuple[VerificationLabel, float]:
        """
        Simplified NLI logic for demonstration.
        In production, use models like:
        - microsoft/deberta-v3-large-nli
        - facebook/bart-large-mnli
        """
        claim_lower = claim.lower()
        evidence_lower = evidence.lower()
        
        # Extract key entities and facts
        claim_entities = self._extract_entities(claim_lower)
        evidence_entities = self._extract_entities(evidence_lower)
        
        # Check for contradictions
        if self._has_contradiction(claim_lower, evidence_lower):
            return VerificationLabel.REFUTED, 0.8
        
        # Check for support
        entity_overlap = len(claim_entities & evidence_entities) / max(len(claim_entities), 1)
        word_overlap = self._word_overlap(claim_lower, evidence_lower)
        
        if entity_overlap > 0.5 and word_overlap > 0.3:
            return VerificationLabel.SUPPORTED, 0.7
        elif entity_overlap > 0.3 or word_overlap > 0.2:
            return VerificationLabel.SUPPORTED, 0.5
        else:
            return VerificationLabel.NOT_ENOUGH_INFO, 0.6
    
    def _extract_entities(self, text: str) -> set:
        """Extract key entities (simplified)"""
        # In production, use NER (Named Entity Recognition)
        words = text.split()
        # Capitalized words are likely entities
        entities = {w for w in words if len(w) > 2 and not w.isspace()}
        return entities
    
    def _word_overlap(self, text1: str, text2: str) -> float:
        """Calculate word overlap ratio"""
        words1 = set(text1.split())
        words2 = set(text2.split())
        
        # Remove common words
        stopwords = {'the', 'a', 'an', 'is', 'was', 'in', 'on', 'at', 'of', 'for', 'to'}
        words1 = words1 - stopwords
        words2 = words2 - stopwords
        
        if not words1:
            return 0.0
        
        return len(words1 & words2) / len(words1)
    
    def _has_contradiction(self, claim: str, evidence: str) -> bool:
        """Check for obvious contradictions"""
        # Simple contradiction patterns
        contradiction_pairs = [
            ('born', 'died'),
            ('germany', 'france'),
            ('1879', '1955'),
            ('2 million', '10 million')
        ]
        
        for word1, word2 in contradiction_pairs:
            if word1 in claim and word2 in evidence:
                # Check if they're talking about the same property
                if any(prop in claim for prop in ['born', 'population', 'year']):
                    return True
        
        return False
    
    def _generate_explanation(self, claim: str, evidence: str, 
                            label: VerificationLabel) -> str:
        """Generate human-readable explanation"""
        if label == VerificationLabel.SUPPORTED:
            return f"The evidence supports the claim."
        elif label == VerificationLabel.REFUTED:
            return f"The evidence contradicts the claim."
        else:
            return f"Not enough information in evidence to verify claim."


# ============================================================================
# STAGE 4: Response Revision
# ============================================================================

class ResponseReviser:
    """
    Revise responses based on verification results.
    """
    
    def revise_response(self, original_response: str, 
                       verification_results: List[Dict]) -> Dict:
        """
        Revise response by removing/flagging unverified claims.
        
        Returns:
            Dictionary with revised response and metadata
        """
        # Classify claims
        supported_claims = [r for r in verification_results 
                          if r['label'] == VerificationLabel.SUPPORTED.value 
                          and r['confidence'] > 0.6]
        refuted_claims = [r for r in verification_results 
                         if r['label'] == VerificationLabel.REFUTED.value]
        unverified_claims = [r for r in verification_results 
                           if r['label'] == VerificationLabel.NOT_ENOUGH_INFO.value]
        
        # Calculate overall reliability score
        total_claims = len(verification_results)
        reliability_score = len(supported_claims) / total_claims if total_claims > 0 else 0
        
        # Determine action
        if len(refuted_claims) > 0:
            action = "REJECT_RESPONSE"
            revised_text = "Response contains false information and has been rejected."
        elif reliability_score < 0.5:
            action = "FLAG_UNCERTAIN"
            revised_text = original_response + "\n\n⚠️ Warning: This response contains unverified claims."
        else:
            action = "ACCEPT"
            revised_text = original_response
        
        return {
            "original_response": original_response,
            "revised_response": revised_text,
            "action": action,
            "reliability_score": reliability_score,
            "total_claims": total_claims,
            "supported_claims": len(supported_claims),
            "refuted_claims": len(refuted_claims),
            "unverified_claims": len(unverified_claims),
            "details": verification_results
        }


# ============================================================================
# COMPLETE PIPELINE
# ============================================================================

class FactCheckingPipeline:
    """
    Complete post-hoc fact-checking pipeline.
    """
    
    def __init__(self):
        self.claim_extractor = ClaimExtractor()
        self.evidence_retriever = EvidenceRetriever()
        self.nli_verifier = NLIVerifier()
        self.response_reviser = ResponseReviser()
    
    def check_response(self, response: str) -> Dict:
        """
        Run complete fact-checking pipeline on a response.
        """
        # Stage 1: Extract claims
        claims = self.claim_extractor.extract_claims(response)
        
        # Stage 2 & 3: Retrieve evidence and verify each claim
        verification_results = []
        
        for claim_dict in claims:
            claim = claim_dict['text']
            
            # Retrieve evidence
            evidence_list = self.evidence_retriever.retrieve_evidence(claim)
            
            if evidence_list:
                # Use best evidence
                best_evidence, score = evidence_list[0]
                
                # Verify claim
                verification = self.nli_verifier.verify_claim(claim, best_evidence)
                verification['claim_type'] = claim_dict['claim_type']
                verification['evidence_score'] = score
                
                verification_results.append(verification)
            else:
                # No evidence found
                verification_results.append({
                    "claim": claim,
                    "evidence": "No evidence found",
                    "label": VerificationLabel.NOT_ENOUGH_INFO.value,
                    "confidence": 0.0,
                    "explanation": "No relevant evidence in knowledge base"
                })
        
        # Stage 4: Revise response
        revision_result = self.response_reviser.revise_response(
            response, verification_results
        )
        
        return revision_result


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    print("="*80)
    print("POST-HOC FACT-CHECKING PIPELINE DEMONSTRATION")
    print("="*80)
    
    pipeline = FactCheckingPipeline()
    
    # Test cases
    test_responses = [
        {
            "name": "Factual Response",
            "text": "Albert Einstein was born in Germany in 1879. He won the Nobel Prize in Physics in 1921."
        },
        {
            "name": "Partially Hallucinated",
            "text": "Albert Einstein was born in Germany. He won the Nobel Prize for his theory of relativity."
        },
        {
            "name": "Completely Hallucinated",
            "text": "Albert Einstein was born in France in 1920. He invented the telephone."
        }
    ]
    
    for i, test in enumerate(test_responses, 1):
        print(f"\n{'='*80}")
        print(f"TEST {i}: {test['name']}")
        print(f"{'='*80}")
        print(f"\nOriginal Response:\n{test['text']}")
        
        # Run fact-checking
        result = pipeline.check_response(test['text'])
        
        print(f"\nVerification Results:")
        print(f"  Total Claims: {result['total_claims']}")
        print(f"  Supported: {result['supported_claims']}")
        print(f"  Refuted: {result['refuted_claims']}")
        print(f"  Unverified: {result['unverified_claims']}")
        print(f"  Reliability Score: {result['reliability_score']:.2f}")
        print(f"  Action: {result['action']}")
        
        print(f"\nClaim-by-Claim Analysis:")
        for j, detail in enumerate(result['details'], 1):
            print(f"\n  Claim {j}: {detail['claim']}")
            print(f"    Label: {detail['label']}")
            print(f"    Confidence: {detail['confidence']:.2f}")
            print(f"    Evidence: {detail['evidence'][:80]}...")
            print(f"    Explanation: {detail['explanation']}")
        
        print(f"\nRevised Response:\n{result['revised_response']}")
    
    print("\n" + "="*80)
    print("DEMONSTRATION COMPLETE")
    print("="*80)
