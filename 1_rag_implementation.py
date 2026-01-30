"""
RAG (Retrieval-Augmented Generation) Implementation
Supporting Section 4.1: Retrieval-Augmented Generation

This demonstrates a complete RAG pipeline with:
- Document chunking and embedding
- Vector similarity search
- Grounded generation
"""

import numpy as np
from typing import List, Tuple
import re

class SimpleRAGSystem:
    """
    A simplified RAG system demonstrating the core concepts.
    In production, use proper embedding models and vector databases.
    """
    
    def __init__(self):
        self.documents = []
        self.embeddings = []
        self.chunk_size = 200  # characters per chunk
        
    def add_documents(self, docs: List[str]):
        """Stage 1: Document Processing - Chunk and embed documents"""
        for doc in docs:
            chunks = self._chunk_document(doc)
            for chunk in chunks:
                self.documents.append(chunk)
                # Simplified embedding (in production, use sentence-transformers, OpenAI, etc.)
                embedding = self._simple_embedding(chunk)
                self.embeddings.append(embedding)
        
    def _chunk_document(self, doc: str) -> List[str]:
        """Split document into overlapping chunks"""
        chunks = []
        words = doc.split()
        chunk_words = []
        char_count = 0
        
        for word in words:
            chunk_words.append(word)
            char_count += len(word) + 1
            
            if char_count >= self.chunk_size:
                chunks.append(' '.join(chunk_words))
                # Overlap: keep last 20% of words
                overlap_size = len(chunk_words) // 5
                chunk_words = chunk_words[-overlap_size:]
                char_count = sum(len(w) + 1 for w in chunk_words)
        
        if chunk_words:
            chunks.append(' '.join(chunk_words))
        
        return chunks
    
    def _simple_embedding(self, text: str) -> np.ndarray:
        """
        Simplified embedding for demonstration.
        In production, use proper models like:
        - sentence-transformers (e.g., all-MiniLM-L6-v2)
        - OpenAI embeddings
        - Cohere embeddings
        """
        # Create a simple bag-of-words style embedding
        words = text.lower().split()
        # Hash words to fixed-size vector
        embedding = np.zeros(128)
        for word in words:
            idx = hash(word) % 128
            embedding[idx] += 1
        # Normalize
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding
    
    def retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """
        Stage 2: Retrieval - Find most similar chunks
        Returns: List of (chunk, similarity_score) tuples
        """
        query_embedding = self._simple_embedding(query)
        
        # Compute cosine similarity with all documents
        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = np.dot(query_embedding, doc_embedding)
            similarities.append((self.documents[i], similarity))
        
        # Sort by similarity and return top_k
        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]
    
    def generate_grounded_response(self, query: str, top_k: int = 3) -> dict:
        """
        Stage 3: Grounded Generation
        Returns response with context and sources
        """
        # Retrieve relevant chunks
        retrieved_chunks = self.retrieve(query, top_k)
        
        # Build context
        context = "\n\n".join([f"[Source {i+1}]: {chunk}" 
                              for i, (chunk, score) in enumerate(retrieved_chunks)])
        
        # Create grounded prompt
        prompt = f"""Based on the following context, answer the question. 
Use ONLY information from the provided context. If the answer is not in the context, say so.

Context:
{context}

Question: {query}

Answer:"""
        
        return {
            "prompt": prompt,
            "retrieved_sources": retrieved_chunks,
            "context": context
        }


# ============================================================================
# EXAMPLE USAGE
# ============================================================================

if __name__ == "__main__":
    # Initialize RAG system
    rag = SimpleRAGSystem()
    
    # Add knowledge base documents
    documents = [
        "Large Language Models (LLMs) are neural networks trained on vast amounts of text data. They use transformer architectures with self-attention mechanisms.",
        
        "Hallucination in LLMs refers to generating factually incorrect or ungrounded information. This occurs because models optimize for statistical plausibility rather than factual accuracy.",
        
        "Retrieval-Augmented Generation (RAG) reduces hallucinations by grounding model outputs in retrieved external knowledge. RAG systems retrieve relevant documents and condition generation on this context.",
        
        "Common causes of hallucination include poor training data quality, knowledge gaps, and lack of verification mechanisms. Models cannot distinguish between memorized patterns and factual knowledge.",
        
        "Detection methods include automated fact-checking against knowledge bases, benchmark evaluations using datasets like TruthfulQA, and uncertainty quantification through token probability analysis."
    ]
    
    rag.add_documents(documents)
    
    # Example queries
    queries = [
        "What causes hallucination in LLMs?",
        "How does RAG reduce hallucinations?",
        "What is the capital of France?"  # Not in knowledge base
    ]
    
    print("="*80)
    print("RAG SYSTEM DEMONSTRATION")
    print("="*80 + "\n")
    
    for query in queries:
        print(f"\nQuery: {query}")
        print("-" * 80)
        
        result = rag.generate_grounded_response(query)
        
        print("\nRetrieved Sources:")
        for i, (chunk, score) in enumerate(result['retrieved_sources'], 1):
            print(f"\n  Source {i} (similarity: {score:.3f}):")
            print(f"  {chunk[:100]}...")
        
        print(f"\n\nGenerated Prompt (to send to LLM):")
        print(result['prompt'][:300] + "...")
        print("\n" + "="*80)


# ============================================================================
# ADVANCED: Query Reformulation (Section 4.1.3)
# ============================================================================

class AdvancedRAGSystem(SimpleRAGSystem):
    """Extended RAG with query reformulation"""
    
    def reformulate_query(self, query: str) -> List[str]:
        """
        Generate multiple query reformulations to improve retrieval coverage.
        In production, use an LLM to generate reformulations.
        """
        reformulations = [query]  # Original query
        
        # Simple keyword expansion
        if "what" in query.lower() and "cause" in query.lower():
            reformulations.append(query.replace("causes", "reasons for"))
            reformulations.append(query.replace("what causes", "why does"))
        
        # Question type variations
        if query.endswith("?"):
            # Convert to statement form
            statement = query[:-1].replace("what is", "").replace("how does", "")
            reformulations.append(statement)
        
        return reformulations
    
    def multi_query_retrieve(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve using multiple query reformulations"""
        all_results = {}
        
        # Get reformulations
        queries = self.reformulate_query(query)
        
        # Retrieve for each query
        for q in queries:
            results = self.retrieve(q, top_k)
            for chunk, score in results:
                # Aggregate scores for same chunks
                if chunk in all_results:
                    all_results[chunk] = max(all_results[chunk], score)
                else:
                    all_results[chunk] = score
        
        # Sort and return top_k
        sorted_results = sorted(all_results.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]


# ============================================================================
# EVALUATION METRICS (Section 4.1.5)
# ============================================================================

def calculate_retrieval_metrics(retrieved: List[str], relevant: List[str], k: int = 3):
    """
    Calculate retrieval quality metrics
    
    Args:
        retrieved: List of retrieved document IDs
        relevant: List of relevant document IDs (ground truth)
        k: Number of top results to consider
    """
    retrieved_at_k = set(retrieved[:k])
    relevant_set = set(relevant)
    
    # Recall@k: Fraction of relevant docs retrieved
    recall_at_k = len(retrieved_at_k & relevant_set) / len(relevant_set) if relevant_set else 0
    
    # Precision@k: Fraction of retrieved docs that are relevant
    precision_at_k = len(retrieved_at_k & relevant_set) / k if k > 0 else 0
    
    # Mean Reciprocal Rank (MRR)
    mrr = 0
    for i, doc in enumerate(retrieved, 1):
        if doc in relevant_set:
            mrr = 1.0 / i
            break
    
    return {
        "recall@k": recall_at_k,
        "precision@k": precision_at_k,
        "mrr": mrr
    }


# Example usage
if __name__ == "__main__":
    retrieved_docs = ["doc1", "doc3", "doc5"]
    relevant_docs = ["doc1", "doc2", "doc3"]
    
    metrics = calculate_retrieval_metrics(retrieved_docs, relevant_docs, k=3)
    print("\nRetrieval Metrics:")
    for metric, value in metrics.items():
        print(f"  {metric}: {value:.3f}")
