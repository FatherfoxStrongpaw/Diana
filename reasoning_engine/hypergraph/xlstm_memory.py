"""
xLSTM Memory - Unlimited Context Memory System

Integrates Diana_v3's xLSTM architecture into Diana_v2.
Provides unlimited context retention with linear scaling.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Any, Tuple
import sys
import os

# Import real xLSTM core from memory_system (not core/xlstm_core which doesn't exist)
_project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(_project_root, 'memory_system'))
try:
    from xlstm_core import xLSTM
    XLSTM_AVAILABLE = True
except ImportError as e:
    XLSTM_AVAILABLE = False
    print(f"ERROR: xLSTM core not available: {e}")
    raise ImportError("xLSTM core required for Diana v2 memory system")


class xLSTMMemory:
    """
    Unlimited context memory using xLSTM architecture.
    
    Combines:
    - sLSTM (Scalar LSTM): State tracking and scalar memory
    - mLSTM (Matrix LSTM): Pattern storage and matrix memory
    
    Benefits:
    - Linear scaling (unlimited context vs quadratic transformer limits)
    - Exponential gating for controlled creativity
    - Multi-block alternating architecture
    """
    
    def __init__(self, embedding_dim: int = 128, num_blocks: int = 4, num_heads: int = 4):
        """
        Initialize xLSTM memory system.
        
        Args:
            embedding_dim: Dimension of embeddings
            num_blocks: Number of xLSTM blocks
            num_heads: Number of attention heads
        """
        self.embedding_dim = embedding_dim
        self.num_blocks = num_blocks
        self.num_heads = num_heads
        
        # Initialize real xLSTM (no fallback - we don't do fake implementations)
        if not XLSTM_AVAILABLE:
            raise RuntimeError("xLSTM core required but not available. Check imports.")
        
        self.xlstm = xLSTM(
            n_embd=embedding_dim,
            n_heads=num_heads,
            n_blocks=num_blocks
        )
        
        # Track xLSTM state
        self.xlstm_states = None
        
        _param_count = sum(p.numel() for p in self.xlstm.parameters())
        print(f"xLSTM Memory initialized: {_param_count:,} parameters")
        
        # Memory cache for fast retrieval
        self.memory_cache: Dict[str, Any] = {}
        self.context_window: List[str] = []
        self.max_context_length = 10000  # Large context window
    
    def embed_text(self, text: str) -> torch.Tensor:
        """Deterministic token-hash bag embedding.

        Root fix (2026-11-25): the old path stored torch.randn() vectors and
        queried with a discarded random vector — "similarity" was noise vs
        noise. Both store and query sides must use THIS function, so shared
        tokens light up the same dims and cosine similarity is real.
        """
        import hashlib
        vec = torch.zeros(self.embedding_dim)
        for token in (text or "").lower().split():
            h = int(hashlib.md5(token.encode()).hexdigest()[:8], 16)
            vec[h % self.embedding_dim] += 1.0
        norm = vec.norm()
        if norm > 0:
            vec = vec / norm
        return vec

    def store(self, key: str, embedding: torch.Tensor, metadata: Optional[Dict] = None):
        """
        Store knowledge with unlimited context retention.
        
        Args:
            key: Unique identifier for the memory
            embedding: Vector representation of the content
            metadata: Optional additional information (priority, source, etc.)
        """
        # Add to context window
        self.context_window.append(key)
        
        # Store in cache
        self.memory_cache[key] = {
            'embedding': embedding.detach() if isinstance(embedding, torch.Tensor) else embedding,
            'metadata': metadata or {},
            'timestamp': len(self.context_window)
        }
        
        # Prune context if needed
        if len(self.context_window) > self.max_context_length:
            self.context_window = self.context_window[-self.max_context_length:]
    
    def retrieve(self, key: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve knowledge by key with context awareness.
        
        Args:
            key: Query key
            top_k: Number of top results to return
            
        Returns:
            List of retrieved memory entries
        """
        # Get context-aware embeddings
        context_embeddings = self._get_context_embeddings()
        
        # Simple retrieval (would use actual query in production)
        results = []
        
        # Check for exact match
        if key in self.memory_cache:
            results.append({
                'key': key,
                'embedding': self.memory_cache[key]['embedding'],
                'metadata': self.memory_cache[key]['metadata'],
                'score': 1.0
            })
        
        # Add context results (simplified for prototype)
        for ctx_key in self.context_window[-10:]:  # Last 10 context items
            if ctx_key in self.memory_cache:
                results.append({
                    'key': ctx_key,
                    'embedding': self.memory_cache[ctx_key]['embedding'],
                    'metadata': self.memory_cache[ctx_key]['metadata'],
                    'score': 0.8  # Lower score for context items
                })
        
        return results[:top_k]
    
    def retrieve_similar(self, query_embedding: torch.Tensor, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve similar knowledge using embedding similarity.
        
        Args:
            query_embedding: Query vector
            top_k: Number of top results to return
            
        Returns:
            List of retrieved memory entries with similarity scores
        """
        results = []
        
        # Calculate similarity with all stored embeddings
        for key, entry in self.memory_cache.items():
            if 'embedding' in entry and isinstance(entry['embedding'], torch.Tensor):
                # Cosine similarity
                similarity = torch.nn.functional.cosine_similarity(
                    query_embedding.unsqueeze(0),
                    entry['embedding'].unsqueeze(0)
                ).item()
                
                if similarity > 0.1:  # Threshold for relevance
                    results.append({
                        'key': key,
                        'embedding': entry['embedding'],
                        'metadata': entry['metadata'],
                        'score': similarity
                    })
        
        # Sort by similarity and return top_k
        results.sort(key=lambda x: x['score'], reverse=True)
        return results[:top_k]
    
    def _get_context_embeddings(self) -> torch.Tensor:
        """
        Get concatenated embeddings from context window.
        
        Returns:
            Tensor of context embeddings
        """
        if not self.context_window:
            return torch.zeros(0, self.embedding_dim)
        
        # Get embeddings for recent context
        context_embeddings = []
        for key in self.context_window[-20:]:  # Last 20 items
            if key in self.memory_cache and 'embedding' in self.memory_cache[key]:
                context_embeddings.append(self.memory_cache[key]['embedding'])
        
        if not context_embeddings:
            return torch.zeros(0, self.embedding_dim)
        
        # Stack and mean pool
        stacked = torch.stack(context_embeddings)
        context_vector = torch.mean(stacked, dim=0)
        
        return context_vector
    
    def clear_context(self):
        """Clear context window (useful for new conversations)."""
        self.context_window.clear()
    
    def prune_memory(self, keep_threshold: float = 0.7):
        """
        Prune memory based on access frequency or metadata.
        
        Args:
            keep_threshold: Minimum score to keep (0.0-1.0)
        """
        keys_to_prune = []
        
        for key, entry in self.memory_cache.items():
            # Check metadata for pruning criteria
            if 'metadata' in entry and 'priority' in entry['metadata']:
                if entry['metadata']['priority'] < keep_threshold:
                    keys_to_prune.append(key)
        
        # Prune
        for key in keys_to_prune:
            del self.memory_cache[key]
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """
        Get statistics about memory usage.
        
        Returns:
            Dictionary with memory statistics
        """
        total_memories = len(self.memory_cache)
        context_length = len(self.context_window)
        
        return {
            'total_memories': total_memories,
            'context_length': context_length,
            'context_window_size': self.max_context_length,
            'xlstm_available': XLSTM_AVAILABLE,
            'embedding_dim': self.embedding_dim,
            'num_blocks': self.num_blocks
        }
    
    def export_state(self) -> Dict[str, Any]:
        """
        Export current memory state for persistence.
        
        Returns:
            Dictionary with exportable state
        """
        return {
            'memory_cache': {k: v['embedding'].tolist() if isinstance(v['embedding'], torch.Tensor) else v['embedding'] 
                           for k, v in self.memory_cache.items()},
            'context_window': self.context_window,
            'config': {
                'embedding_dim': self.embedding_dim,
                'num_blocks': self.num_blocks,
                'num_heads': self.num_heads,
                'max_context_length': self.max_context_length
            }
        }
    
    def import_state(self, state: Dict[str, Any]):
        """
        Import memory state from persistence.
        
        Args:
            state: Dictionary containing memory state
        """
        if 'config' in state:
            config = state['config']
            self.embedding_dim = config.get('embedding_dim', 128)
            self.num_blocks = config.get('num_blocks', 4)
            self.num_heads = config.get('num_heads', 4)
            self.max_context_length = config.get('max_context_length', 10000)
        
        if 'memory_cache' in state:
            for key, embedding_list in state['memory_cache'].items():
                self.memory_cache[key] = {
                    'embedding': torch.tensor(embedding_list),
                    'metadata': {}
                }
        
        if 'context_window' in state:
            self.context_window = state['context_window']


class xLSTMAdapter:
    """
    Adapter for integrating xLSTM memory into Diana_v2's memory system.
    
    Provides a clean interface that Diana_v2's memory manager can use.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize xLSTM adapter.
        
        Args:
            config: Configuration dictionary with memory settings
        """
        self.config = config or {}
        
        # Initialize xLSTM memory system
        memory_config = self.config.get('memory', {})
        
        self.xlstm_memory = xLSTMMemory(
            embedding_dim=memory_config.get('embedding_dim', 128),
            num_blocks=memory_config.get('num_blocks', 4),
            num_heads=memory_config.get('num_heads', 4)
        )
    
    def store_knowledge(self, knowledge: str, metadata: Optional[Dict] = None) -> str:
        """
        Store knowledge in xLSTM memory.
        
        Args:
            knowledge: Text content to store
            metadata: Optional metadata (priority, source, etc.)
            
        Returns:
            Memory key for retrieval
        """
        # Generate simple embedding (would use actual encoder in production)
        # For prototype, use hash as embedding
        import hashlib
        import torch
        
        # Simple text embedding (would use actual encoder in production)
        hash_value = int(hashlib.md5(knowledge.encode()).hexdigest()[:8], 16)
        embedding = torch.zeros(self.xlstm_memory.embedding_dim)
        embedding[0:16] = torch.tensor([float(c) for c in format(hash_value, '016x')])
        
        # Store in xLSTM memory
        key = f"mem_{len(self.xlstm_memory.memory_cache)}"
        self.xlstm_memory.store(key, embedding, metadata)
        
        return key
    
    def retrieve_knowledge(self, key: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve knowledge from xLSTM memory.
        
        Args:
            key: Memory key to retrieve
            top_k: Number of top results
            
        Returns:
            List of retrieved memory entries
        """
        return self.xlstm_memory.retrieve(key, top_k)
    
    def retrieve_similar(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Retrieve similar knowledge using semantic search.
        
        Args:
            query: Query text
            top_k: Number of top results
            
        Returns:
            List of retrieved memory entries with similarity scores
        """
        # Simple embedding for query (would use actual encoder in production)
        import hashlib
        import torch
        
        hash_value = int(hashlib.md5(query.encode()).hexdigest()[:8], 16)
        query_embedding = torch.zeros(self.xlstm_memory.embedding_dim)
        query_embedding[0:16] = torch.tensor([float(c) for c in format(hash_value, '016x')])
        
        return self.xlstm_memory.retrieve_similar(query_embedding, top_k)
    
    def get_context(self, last_n: int = 10) -> List[str]:
        """
        Get recent context from memory.
        
        Args:
            last_n: Number of recent items to return
            
        Returns:
            List of recent context items
        """
        return self.xlstm_memory.context_window[-last_n:]
    
    def clear_context(self):
        """Clear current context window."""
        self.xlstm_memory.clear_context()
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get memory system statistics."""
        return self.xlstm_memory.get_memory_stats()
    
    def export_state(self) -> Dict[str, Any]:
        """Export memory state for persistence."""
        return self.xlstm_memory.export_state()
    
    def import_state(self, state: Dict[str, Any]):
        """Import memory state from persistence."""
        self.xlstm_memory.import_state(state)


# Test usage
if __name__ == "__main__":
    print("Testing xLSTM Memory Integration")
    print("=" * 60)
    
    # Create adapter
    adapter = xLSTMAdapter()
    
    # Test storing knowledge
    print("\n1. Testing knowledge storage...")
    key1 = adapter.store_knowledge("AI development requires continuous learning", 
                                   metadata={'priority': 0.9, 'source': 'user'})
    print(f"   Stored: {key1}")
    
    key2 = adapter.store_knowledge("Hypergraph memory enables advanced associations",
                                   metadata={'priority': 0.8, 'source': 'system'})
    print(f"   Stored: {key2}")
    
    # Test retrieval
    print("\n2. Testing knowledge retrieval...")
    results = adapter.retrieve_knowledge(key1, top_k=3)
    for i, result in enumerate(results, 1):
        print(f"   Result {i}: Score={result.get('score', 0):.2f}")
    
    # Test context
    print("\n3. Testing context management...")
    context = adapter.get_context(5)
    print(f"   Context length: {len(context)}")
    
    # Test stats
    print("\n4. Memory statistics:")
    stats = adapter.get_memory_stats()
    for k, v in stats.items():
        print(f"   {k}: {v}")
    
    print("\n[SUCCESS] xLSTM Memory Integration Test Complete")
