"""
Hypergraph-xLSTM Integration for Diana_v2

Integrates hypergraph multi-dimensional relationships with xLSTM unlimited context memory.
Provides unified memory system combining structural and sequential memory.

Key Features:
- Dual memory architecture (hypergraph + xLSTM)
- Cross-system queries
- Unified retrieval interface
- Pattern discovery with context
"""

import numpy as np
from typing import Dict, List, Set, Any, Optional
import logging
import sys
import os

# Import hypergraph memory and xLSTM memory — use absolute imports
# with sys.path manipulation so they work both as package and standalone
_hg_dir = os.path.dirname(os.path.abspath(__file__))
_proj_root = os.path.dirname(os.path.dirname(_hg_dir))
if _hg_dir not in sys.path:
    sys.path.insert(0, _hg_dir)
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

from hypergraph_memory import (
    HypergraphMemory,
    Hyperedge,
    HypergraphNode,
    HyperedgeType
)

# Import xLSTM memory
try:
    from xlstm_memory import xLSTMMemory
    XLSTM_AVAILABLE = True
except ImportError:
    XLSTM_AVAILABLE = False
    logging.warning("xLSTM memory not available")

logger = logging.getLogger(__name__)


class HypergraphxLSTMIntegration:
    """
    Integration layer between hypergraph and xLSTM memory systems.
    
    Combines multi-dimensional relationship modeling with unlimited context retention
    for a powerful dual-memory architecture.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize hypergraph-xLSTM integration.
        
        Args:
            config: Configuration dictionary with parameters
        """
        self.config = config or {}
        
        # Initialize hypergraph memory
        self.hypergraph = HypergraphMemory(config)
        
        # Initialize xLSTM memory if available
        if XLSTM_AVAILABLE:
            xlstm_config = self.config.get('xlstm', {})
            self.xlstm = xLSTMMemory(
                embedding_dim=xlstm_config.get('embedding_dim', 128),
                num_blocks=xlstm_config.get('num_blocks', 4),
                num_heads=xlstm_config.get('num_heads', 4)
            )
            logger.info("Hypergraph-xLSTM integration initialized")
        else:
            self.xlstm = None
            logger.warning("Hypergraph-xLSTM integration initialized without xLSTM")
        
        # Integration state
        self.cross_references: Dict[str, Set[str]] = {}  # node_id -> xlstm_keys
        self.integration_stats = {
            'dual_queries': 0,
            'hypergraph_only_queries': 0,
            'xlstm_only_queries': 0
        }
    
    def add_knowledge(
        self,
        node_id: str,
        content: str,
        related_nodes: Optional[List[str]] = None,
        relationship_type: HyperedgeType = HyperedgeType.ASSOCIATIVE,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Add knowledge to both hypergraph and xLSTM systems.
        
        Args:
            node_id: Unique identifier
            content: Knowledge content
            related_nodes: List of related node IDs
            relationship_type: Type of relationship
            embedding: Vector representation
            metadata: Optional metadata
            
        Returns:
            True if added successfully
        """
        # Root fix 2026-11-25 (CIS persistence): generate the embedding
        # BEFORE creating the hypergraph node and share it with BOTH stores.
        # The old order created the node with embedding=None, which
        # HypergraphNode turns into np.zeros(128) — so export_dual_state
        # saved a zero vector and restored recall was dead (cos=0 with
        # every query embedding).
        if embedding is None and self.xlstm:
            # Deterministic token-hash embedding (root fix 2026-11-25:
            # was torch.randn() — random noise, made similarity recall
            # meaningless). Same function as the query side, so shared
            # tokens actually light up the same dims.
            embedding = self.xlstm.embed_text(content)
        else:
            # Convert numpy to torch if needed
            import torch
            if isinstance(embedding, np.ndarray):
                embedding = torch.from_numpy(embedding).float()

        # Add to hypergraph (now with the real embedding)
        success = self.hypergraph.add_node(node_id, content, embedding, metadata)
        
        if not success:
            return False
        
        # Add hyperedge if related nodes provided
        if related_nodes:
            # Ensure all related nodes exist
            for node in related_nodes:
                if node not in self.hypergraph.nodes:
                    self.hypergraph.add_node(node, f"Related to {node_id}")
            
            # Create hyperedge
            edge_id = f"edge_{len(self.hypergraph.hyperedges)}"
            all_nodes = [node_id] + related_nodes
            self.hypergraph.add_hyperedge(
                edge_id,
                all_nodes,
                relationship_type,
                weight=0.8,
                metadata=metadata
            )
        
        # Add to xLSTM if available
        if self.xlstm:
            # Embedding already prepared above (or caller-provided)
            # Store in xLSTM with node_id as key
            self.xlstm.store(node_id, embedding, metadata)
            
            # Create cross-reference
            if node_id not in self.cross_references:
                self.cross_references[node_id] = set()
            self.cross_references[node_id].add(node_id)
        
        return True
    
    def query_dual_memory(
        self,
        query: str,
        node_ids: Optional[List[str]] = None,
        edge_types: Optional[List[HyperedgeType]] = None,
        min_weight: float = 0.5,
        top_k: int = 10
    ) -> Dict[str, Any]:
        """
        Query both hypergraph and xLSTM systems.
        
        Args:
            query: Query string
            node_ids: Optional starting node IDs
            edge_types: Optional edge type filters
            min_weight: Minimum relationship weight
            top_k: Maximum results per system
            
        Returns:
            Dictionary with combined results
        """
        self.integration_stats['dual_queries'] += 1
        
        results = {
            'hypergraph': [],
            'xlstm': [],
            'combined': []
        }
        
        # Query hypergraph
        if node_ids:
            hypergraph_results = self.hypergraph.query_hypergraph(
                node_ids,
                edge_types,
                min_weight,
                top_k
            )
            results['hypergraph'] = hypergraph_results
        else:
            self.integration_stats['hypergraph_only_queries'] += 1
        
        # Query xLSTM if available
        if self.xlstm:
            # Root fix (2026-11-25): the old code built np.random.randn()
            # and threw it away, then called retrieve() — a stub that never
            # encoded the query. Encode the query with the SAME deterministic
            # function the store side uses, then real cosine retrieve_similar.
            query_embedding = self.xlstm.embed_text(query)
            xlstm_results = self.xlstm.retrieve_similar(query_embedding, top_k=top_k)
            results['xlstm'] = xlstm_results
        else:
            self.integration_stats['xlstm_only_queries'] += 1
        
        # Combine results
        results['combined'] = self._combine_results(results['hypergraph'], results['xlstm'])
        
        return results
    
    def _combine_results(
        self,
        hypergraph_results: List[Dict],
        xlstm_results: List[Dict]
    ) -> List[Dict[str, Any]]:
        """
        Combine results from both systems.
        
        Args:
            hypergraph_results: Results from hypergraph
            xlstm_results: Results from xLSTM
            
        Returns:
            Combined and ranked results
        """
        combined = []
        
        # Add hypergraph results with system tag
        for result in hypergraph_results:
            combined.append({
                'source': 'hypergraph',
                'score': result['weight'],
                'data': result
            })
        
        # Add xLSTM results with system tag
        for result in xlstm_results:
            combined.append({
                'source': 'xlstm',
                'score': result.get('score', 0),
                'data': result
            })
        
        # Sort by score
        combined.sort(key=lambda x: x['score'], reverse=True)
        
        return combined
    
    def discover_patterns_with_context(
        self,
        min_nodes: int = 3,
        min_weight: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Discover patterns in hypergraph with xLSTM context.
        
        Args:
            min_nodes: Minimum nodes in pattern
            min_weight: Minimum weight threshold
            
        Returns:
            List of patterns with context
        """
        # Get patterns from hypergraph
        patterns = self.hypergraph.discover_multidimensional_patterns(
            min_nodes,
            min_weight
        )
        
        # Add xLSTM context if available
        if self.xlstm:
            for pattern in patterns:
                # Get content for pattern nodes
                contexts = []
                for node_id in pattern['nodes']:
                    node = self.hypergraph.get_node(node_id)
                    if node:
                        # Retrieve similar knowledge from xLSTM
                        xlstm_results = self.xlstm.retrieve_similar(
                            node.content,
                            top_k=2
                        )
                        contexts.append({
                            'node_id': node_id,
                            'content': node.content,
                            'xlstm_context': xlstm_results
                        })
                
                pattern['contexts'] = contexts
        
        return patterns
    
    def find_multidimensional_associations(
        self,
        node_id: str,
        max_depth: int = 2
    ) -> Dict[str, Any]:
        """
        Find multi-dimensional associations with context.
        
        Args:
            node_id: Starting node
            max_depth: Search depth
            
        Returns:
            Dictionary with associations and context
        """
        # Find connected nodes in hypergraph
        connected = self.hypergraph.find_connected_nodes(node_id, max_depth)
        
        result = {
            'node_id': node_id,
            'connections': connected,
            'contexts': {}
        }
        
        # Add xLSTM context if available
        if self.xlstm:
            for depth, nodes in connected.items():
                for node in nodes:
                    if node not in result['contexts']:
                        hyper_node = self.hypergraph.get_node(node)
                        if hyper_node:
                            xlstm_results = self.xlstm.retrieve_similar(
                                hyper_node.content,
                                top_k=2
                            )
                            result['contexts'][node] = {
                                'content': hyper_node.content,
                                'xlstm_results': xlstm_results
                            }
        
        return result
    
    def get_integration_statistics(self) -> Dict[str, Any]:
        """
        Get statistics about hypergraph-xLSTM integration.
        
        Returns:
            Dictionary with statistics
        """
        stats = {
            'hypergraph_stats': self.hypergraph.get_statistics(),
            'integration_stats': self.integration_stats.copy(),
            'cross_references': len(self.cross_references),
            'xlstm_available': XLSTM_AVAILABLE
        }
        
        # Add xLSTM stats if available
        if self.xlstm:
            stats['xlstm_stats'] = self.xlstm.get_memory_stats()
        
        return stats
    
    def export_dual_state(self) -> Dict[str, Any]:
        """
        Export state from both systems.
        
        Returns:
            Dictionary with exportable state
        """
        return {
            'hypergraph_state': self.hypergraph.export_state(),
            'cross_references': {k: list(v) for k, v in self.cross_references.items()},
            'xlstm_available': XLSTM_AVAILABLE
        }
    
    def import_dual_state(self, state: Dict[str, Any]):
        """
        Import state for both systems.
        
        Args:
            state: Dictionary containing state
        """
        # Import hypergraph state
        if 'hypergraph_state' in state:
            self.hypergraph.import_state(state['hypergraph_state'])
        
        # Import cross-references
        if 'cross_references' in state:
            self.cross_references = {k: set(v) for k, v in state['cross_references'].items()}


# Test usage
if __name__ == "__main__":
    print("Hypergraph-xLSTM Integration Test")
    print("=" * 60)
    
    # Create integration
    integration = HypergraphxLSTMIntegration()
    
    # Test 1: Add knowledge
    print("\n1. Adding knowledge...")
    integration.add_knowledge(
        "concept1",
        "Artificial Intelligence",
        related_nodes=["concept2", "concept3"],
        relationship_type=HyperedgeType.HIERARCHICAL
    )
    integration.add_knowledge("concept2", "Machine Learning")
    integration.add_knowledge("concept3", "Neural Networks")
    integration.add_knowledge("concept4", "Deep Learning")
    print("   Added knowledge to both systems")
    
    # Test 2: Query dual memory
    print("\n2. Querying dual memory...")
    results = integration.query_dual_memory(
        query="neural networks",
        node_ids=["concept1"],
        min_weight=0.5
    )
    print(f"   Hypergraph results: {len(results['hypergraph'])}")
    print(f"   xLSTM results: {len(results['xlstm'])}")
    print(f"   Combined results: {len(results['combined'])}")
    
    # Test 3: Discover patterns
    print("\n3. Discovering patterns with context...")
    patterns = integration.discover_patterns_with_context(min_nodes=2, min_weight=0.5)
    print(f"   Found {len(patterns)} patterns")
    for pattern in patterns:
        print(f"   - {pattern['edge_type']}: {pattern['weight']:.2f} ({pattern['node_count']} nodes)")
    
    # Test 4: Find associations
    print("\n4. Finding multi-dimensional associations...")
    associations = integration.find_multidimensional_associations("concept1", max_depth=2)
    print(f"   Found associations at depths: {list(associations['connections'].keys())}")
    
    # Test 5: Get statistics
    print("\n5. Integration statistics:")
    stats = integration.get_integration_statistics()
    print(f"   Hypergraph nodes: {stats['hypergraph_stats']['total_nodes']}")
    print(f"   Hypergraph hyperedges: {stats['hypergraph_stats']['total_hyperedges']}")
    print(f"   Dual queries: {stats['integration_stats']['dual_queries']}")
    print(f"   Cross-references: {stats['cross_references']}")
    print(f"   xLSTM available: {stats['xlstm_available']}")
    
    print("\n✅ Hypergraph-xLSTM Integration Test Complete")
