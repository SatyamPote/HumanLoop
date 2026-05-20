"""
HumanLoop v2 — Vector Store (TF-IDF Semantic Memory)
=====================================================
Enables semantic search over past conversations using TF-IDF vectors
and cosine similarity. Supports persistence to disk.
"""

import os
import pickle
from datetime import datetime
from typing import Dict, List, Tuple, Any, Optional

import numpy as np

import config


class VectorStore:
    """TF-IDF based semantic memory store.
    
    Stores conversation messages with metadata and enables
    semantic similarity search using cosine distance.
    """
    
    def __init__(self, store_path: str = None):
        self.store_path = store_path or config.VECTOR_STORE_PATH
        
        self.documents: List[str] = []
        self.metadata: List[Dict[str, Any]] = []
        self.vectorizer = None
        self.doc_matrix = None
        self._fitted_count = 0  # Number of docs when last fitted
        
        # Load existing store if available
        if os.path.exists(self.store_path):
            self.load()
        else:
            self._init_vectorizer()
    
    def _init_vectorizer(self):
        """Initialize a fresh TF-IDF vectorizer."""
        try:
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vectorizer = TfidfVectorizer(
                max_features=5000,
                ngram_range=(1, 2),
                stop_words="english",
                sublinear_tf=True,
                min_df=1,
                max_df=0.95
            )
        except ImportError:
            print("[VectorStore] Warning: scikit-learn not installed. Semantic search disabled.")
            self.vectorizer = None
    
    @property
    def document_count(self) -> int:
        """Number of documents in the store."""
        return len(self.documents)
    
    def add_document(self, text: str, metadata: Dict[str, Any] = None) -> None:
        """Add a document to the store.
        
        Args:
            text: The text content to store and search
            metadata: Optional dict with user_id, session_id, timestamp, emotions, etc.
        """
        if not text or not text.strip():
            return
        
        self.documents.append(text.strip())
        self.metadata.append(metadata or {})
        
        # Auto-refit if threshold reached
        if self.needs_refit():
            self.refit()
    
    def search(
        self, query: str, top_k: int = 5, min_score: float = 0.05
    ) -> List[Tuple[str, Dict[str, Any], float]]:
        """Search for documents similar to the query.
        
        Args:
            query: Search query text
            top_k: Number of results to return
            min_score: Minimum cosine similarity score to include
        
        Returns:
            List of (document_text, metadata, similarity_score) tuples,
            ranked by descending similarity.
        """
        if self.vectorizer is None or self.doc_matrix is None or len(self.documents) == 0:
            return []
        
        if not query or not query.strip():
            return []
        
        try:
            from sklearn.metrics.pairwise import cosine_similarity
            
            query_vec = self.vectorizer.transform([query])
            scores = cosine_similarity(query_vec, self.doc_matrix).flatten()
            
            # Get top-k indices
            top_indices = np.argsort(scores)[-top_k:][::-1]
            
            results = []
            for idx in top_indices:
                score = float(scores[idx])
                if score >= min_score:
                    results.append((
                        self.documents[idx],
                        self.metadata[idx],
                        score
                    ))
            
            return results
        except Exception as e:
            print(f"[VectorStore] Search error: {e}")
            return []
    
    def needs_refit(self) -> bool:
        """Check if the vectorizer needs re-fitting.
        
        Returns True if the number of unfitted documents exceeds
        the refit threshold percentage.
        """
        if self._fitted_count == 0 and len(self.documents) >= 3:
            return True
        
        if self._fitted_count == 0:
            return False
        
        growth = (len(self.documents) - self._fitted_count) / max(self._fitted_count, 1)
        return growth >= config.MEMORY_REFIT_THRESHOLD
    
    def refit(self) -> None:
        """Re-train the TF-IDF vectorizer on all documents."""
        if self.vectorizer is None or len(self.documents) < 2:
            return
        
        try:
            self.doc_matrix = self.vectorizer.fit_transform(self.documents)
            self._fitted_count = len(self.documents)
            self.save()
        except Exception as e:
            print(f"[VectorStore] Refit error: {e}")
    
    def save(self) -> None:
        """Persist the vector store to disk."""
        try:
            os.makedirs(os.path.dirname(self.store_path), exist_ok=True)
            data = {
                "documents": self.documents,
                "metadata": self.metadata,
                "vectorizer": self.vectorizer,
                "doc_matrix": self.doc_matrix,
                "fitted_count": self._fitted_count,
            }
            with open(self.store_path, "wb") as f:
                pickle.dump(data, f)
        except Exception as e:
            print(f"[VectorStore] Save error: {e}")
    
    def load(self) -> None:
        """Load the vector store from disk."""
        try:
            with open(self.store_path, "rb") as f:
                data = pickle.load(f)
            self.documents = data.get("documents", [])
            self.metadata = data.get("metadata", [])
            self.vectorizer = data.get("vectorizer", None)
            self.doc_matrix = data.get("doc_matrix", None)
            self._fitted_count = data.get("fitted_count", 0)
            
            if self.vectorizer is None:
                self._init_vectorizer()
        except Exception as e:
            print(f"[VectorStore] Load error: {e}")
            self._init_vectorizer()
    
    def clear(self) -> None:
        """Clear all documents and reset the store."""
        self.documents = []
        self.metadata = []
        self.doc_matrix = None
        self._fitted_count = 0
        self._init_vectorizer()
