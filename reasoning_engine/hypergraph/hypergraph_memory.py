"""
Hypergraph Memory System for Diana_v2

Implements multi-dimensional relationship system for advanced association discovery.
Hypergraphs enable edges connecting multiple vertices (not just pairs).

Key Concepts:
- Hypergraph: Generalization of graphs where edges can connect multiple nodes
- Hyperedge: Relationship between multiple nodes (not just pairs)
- Multi-dimensional relationships: Complex associations beyond pairwise connections
- Advanced association discovery: Finding non-obvious connections
"""

import numpy as np
from typing import Dict, List, Set, Any, Optional, Tuple
from enum import Enum
import logging
from collections import defaultdict
from datetime import datetime

logger = logging.getLogger(__name__)


class HyperedgeType(Enum):
    """Types of hyperedges"""
    CAUSAL = "causal"           # Cause-effect relationship
    ASSOCIATIVE = "associative" # Related concepts
    HIERARCHICAL = "hierarchical" # Parent-child relationships
    TEMPORAL = "temporal"       # Time-based sequences
    SEMANTIC = "semantic"       # Meaning-based connections
    CONCEPTUAL = "conceptual"   # Abstract relationships


class Hyperedge:
    """
    Represents a relationship between multiple nodes in a hypergraph.
    
    Unlike standard graphs where edges connect 2 nodes, hyperedges can
    connect any number of nodes, enabling multi-dimensional relationships.
    """
    
    def __init__(
        self,
        edge_id: str,
        nodes: Set[str],
        edge_type: HyperedgeType,
        weight: float = 1.0,
        metadata: Optional[Dict] = None
    ):
        """
        Initialize hyperedge.
        
        Args:
            edge_id: Unique identifier for this hyperedge
            nodes: Set of node IDs connected by this hyperedge
            edge_type: Type of relationship
            weight: Strength of the relationship (0.0-1.0)
            metadata: Optional additional information
        """
        self.edge_id = edge_id
        self.nodes = set(nodes)
        self.edge_type = edge_type
        self.weight = max(0.0, min(1.0, weight))
        self.metadata = metadata or {}
        self.created_at = datetime.now()
        self.access_count = 0
    
    def contains_node(self, node_id: str) -> bool:
        """Check if node is in this hyperedge."""
        return node_id in self.nodes
    
    def get_size(self) -> int:
        """Get number of nodes in hyperedge."""
        return len(self.nodes)
    
    def strengthen(self, amount: float = 0.1):
        """Increase weight of hyperedge."""
        self.weight = min(1.0, self.weight + amount)
    
    def weaken(self, amount: float = 0.1):
        """Decrease weight of hyperedge."""
        self.weight = max(0.0, self.weight - amount)
    
    def access(self):
        """Record access to this hyperedge."""
        self.access_count += 1
    
    def __repr__(self) -> str:
        return f"Hyperedge({self.edge_id}, {self.edge_type.value}, weight={self.weight:.2f}, nodes={len(self.nodes)})"


class HypergraphNode:
    """
    Represents a node (entity/concept) in the hypergraph.
    """
    
    def __init__(
        self,
        node_id: str,
        content: str,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None
    ):
        """
        Initialize hypergraph node.
        
        Args:
            node_id: Unique identifier
            content: Text content or description
            embedding: Vector representation (optional)
            metadata: Optional additional information
        """
        self.node_id = node_id
        self.content = content
        self.embedding = embedding if embedding is not None else np.zeros(128)
        self.metadata = metadata or {}
        self.hyperedges = set()  # Set of hyperedge IDs containing this node
        self.created_at = datetime.now()
        self.access_count = 0
    
    def add_hyperedge(self, edge_id: str):
        """Add hyperedge to this node."""
        self.hyperedges.add(edge_id)
    
    def remove_hyperedge(self, edge_id: str):
        """Remove hyperedge from this node."""
        self.hyperedges.discard(edge_id)
    
    def get_hyperedge_count(self) -> int:
        """Get number of hyperedges containing this node."""
        return len(self.hyperedges)
    
    def access(self):
        """Record access to this node."""
        self.access_count += 1
    
    def __repr__(self) -> str:
        return f"HypergraphNode({self.node_id}, hyperedges={len(self.hyperedges)})"


class HypergraphMemory:
    """
    Multi-dimensional relationship system using hypergraphs.
    
    Enables advanced association discovery by modeling complex
    relationships beyond simple pairwise connections.
    """
    
    def __init__(self, config: Optional[Dict] = None):
        """
        Initialize hypergraph memory system.
        
        Args:
            config: Configuration dictionary
        """
        self.config = config or {}
        
        # Storage
        self.nodes: Dict[str, HypergraphNode] = {}
        self.hyperedges: Dict[str, Hyperedge] = {}
        
        # Indexes for fast lookup
        self.node_to_hyperedges: Dict[str, Set[str]] = defaultdict(set)
        self.hyperedge_type_index: Dict[HyperedgeType, Set[str]] = defaultdict(set)
        
        # Statistics
        self.total_queries = 0
        self.total_insertions = 0
        
        logger.info("Hypergraph Memory initialized")
    
    def add_node(
        self,
        node_id: str,
        content: str,
        embedding: Optional[np.ndarray] = None,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Add a node to the hypergraph.
        
        Args:
            node_id: Unique identifier
            content: Text content
            embedding: Vector representation
            metadata: Optional metadata
            
        Returns:
            True if added, False if already exists
        """
        if node_id in self.nodes:
            logger.warning(f"Node {node_id} already exists")
            return False
        
        node = HypergraphNode(node_id, content, embedding, metadata)
        self.nodes[node_id] = node
        self.total_insertions += 1
        
        logger.debug(f"Added node: {node_id}")
        return True
    
    def add_hyperedge(
        self,
        edge_id: str,
        node_ids: List[str],
        edge_type: HyperedgeType,
        weight: float = 1.0,
        metadata: Optional[Dict] = None
    ) -> bool:
        """
        Add a hyperedge connecting multiple nodes.
        
        Args:
            edge_id: Unique identifier
            node_ids: List of node IDs to connect
            edge_type: Type of relationship
            weight: Strength of relationship
            metadata: Optional metadata
            
        Returns:
            True if added, False if error
        """
        # Validate nodes exist
        missing_nodes = [nid for nid in node_ids if nid not in self.nodes]
        if missing_nodes:
            logger.error(f"Missing nodes: {missing_nodes}")
            return False
        
        if edge_id in self.hyperedges:
            logger.warning(f"Hyperedge {edge_id} already exists")
            return False
        
        # Create hyperedge
        hyperedge = Hyperedge(edge_id, set(node_ids), edge_type, weight, metadata)
        self.hyperedges[edge_id] = hyperedge
        
        # Update indexes
        for node_id in node_ids:
            self.nodes[node_id].add_hyperedge(edge_id)
            self.node_to_hyperedges[node_id].add(edge_id)
        
        self.hyperedge_type_index[edge_type].add(edge_id)
        
        logger.debug(f"Added hyperedge: {edge_id} connecting {len(node_ids)} nodes")
        return True
    
    def get_node(self, node_id: str) -> Optional[HypergraphNode]:
        """
        Get a node by ID.
        
        Args:
            node_id: Node identifier
            
        Returns:
            HypergraphNode or None
        """
        node = self.nodes.get(node_id)
        if node:
            node.access()
        return node
    
    def get_hyperedge(self, edge_id: str) -> Optional[Hyperedge]:
        """
        Get a hyperedge by ID.
        
        Args:
            edge_id: Edge identifier
            
        Returns:
            Hyperedge or None
        """
        hyperedge = self.hyperedges.get(edge_id)
        if hyperedge:
            hyperedge.access()
        return hyperedge
    
    def find_connected_nodes(
        self,
        node_id: str,
        max_depth: int = 2
    ) -> Dict[str, Set[str]]:
        """
        Find all nodes connected to a given node through hyperedges.
        
        Args:
            node_id: Starting node
            max_depth: Maximum search depth
            
        Returns:
            Dictionary mapping depth to set of connected node IDs
        """
        if node_id not in self.nodes:
            return {}
        
        visited = {node_id}
        result = {0: set([node_id])}
        
        for depth in range(1, max_depth + 1):
            connected = set()
            
            # Get all hyperedges from nodes at previous depth
            for node in result[depth - 1]:
                for edge_id in self.node_to_hyperedges.get(node, set()):
                    hyperedge = self.hyperedges.get(edge_id)
                    if hyperedge:
                        # Add all nodes in hyperedge except current node
                        connected.update(hyperedge.nodes - {node})
            
            # Filter visited nodes
            connected = connected - visited
            visited.update(connected)
            
            if not connected:
                break
            
            result[depth] = connected
        
        return result
    
    def find_associations(
        self,
        node_ids: List[str],
        edge_type: Optional[HyperedgeType] = None,
        min_weight: float = 0.0
    ) -> List[Hyperedge]:
        """
        Find hyperedges connecting given nodes.
        
        Args:
            node_ids: List of node IDs
            edge_type: Optional filter by edge type
            min_weight: Minimum weight threshold
            
        Returns:
            List of hyperedges
        """
        # Get hyperedges containing any of the nodes
        candidate_edges = set()
        for node_id in node_ids:
            candidate_edges.update(self.node_to_hyperedges.get(node_id, set()))
        
        # Filter by edge type and weight
        results = []
        for edge_id in candidate_edges:
            hyperedge = self.hyperedges.get(edge_id)
            if not hyperedge:
                continue
            
            if edge_type and hyperedge.edge_type != edge_type:
                continue
            
            if hyperedge.weight < min_weight:
                continue
            
            results.append(hyperedge)
        
        # Sort by weight (descending)
        results.sort(key=lambda h: h.weight, reverse=True)
        
        return results
    
    def query_hypergraph(
        self,
        query_nodes: List[str],
        edge_types: Optional[List[HyperedgeType]] = None,
        min_weight: float = 0.5,
        max_results: int = 10
    ) -> List[Dict[str, Any]]:
        """
        Query hypergraph for related nodes and relationships.
        
        Args:
            query_nodes: Starting nodes
            edge_types: Optional list of edge types to filter
            min_weight: Minimum relationship strength
            max_results: Maximum number of results
            
        Returns:
            List of dictionaries with query results
        """
        self.total_queries += 1
        
        results = []
        
        # Find hyperedges connecting query nodes
        hyperedges = self.find_associations(query_nodes, None, min_weight)
        
        for hyperedge in hyperedges:
            if edge_types and hyperedge.edge_type not in edge_types:
                continue
            
            # Get node details
            node_details = []
            for node_id in hyperedge.nodes:
                node = self.nodes.get(node_id)
                if node:
                    node_details.append({
                        'node_id': node_id,
                        'content': node.content,
                        'access_count': node.access_count
                    })
            
            results.append({
                'edge_id': hyperedge.edge_id,
                'edge_type': hyperedge.edge_type.value,
                'weight': hyperedge.weight,
                'nodes': node_details,
                'metadata': hyperedge.metadata
            })
            
            if len(results) >= max_results:
                break
        
        return results
    
    def discover_multidimensional_patterns(
        self,
        min_nodes: int = 3,
        min_weight: float = 0.7
    ) -> List[Dict[str, Any]]:
        """
        Discover multi-dimensional patterns in the hypergraph.
        
        Finds hyperedges connecting many nodes with high weights,
        indicating strong multi-dimensional relationships.
        
        Args:
            min_nodes: Minimum number of nodes in pattern
            min_weight: Minimum weight threshold
            
        Returns:
            List of pattern descriptions
        """
        patterns = []
        
        for hyperedge in self.hyperedges.values():
            if len(hyperedge.nodes) >= min_nodes and hyperedge.weight >= min_weight:
                patterns.append({
                    'edge_id': hyperedge.edge_id,
                    'edge_type': hyperedge.edge_type.value,
                    'weight': hyperedge.weight,
                    'node_count': len(hyperedge.nodes),
                    'nodes': list(hyperedge.nodes)
                })
        
        # Sort by weight
        patterns.sort(key=lambda p: p['weight'], reverse=True)
        
        return patterns
    
    def get_statistics(self) -> Dict[str, Any]:
        """
        Get hypergraph memory statistics.
        
        Returns:
            Dictionary with statistics
        """
        # Calculate hyperedge type distribution
        type_distribution = defaultdict(int)
        for hyperedge in self.hyperedges.values():
            type_distribution[hyperedge.edge_type.value] += 1
        
        return {
            'total_nodes': len(self.nodes),
            'total_hyperedges': len(self.hyperedges),
            'total_queries': self.total_queries,
            'total_insertions': self.total_insertions,
            'edge_type_distribution': dict(type_distribution),
            'avg_hyperedge_size': np.mean([h.get_size() for h in self.hyperedges.values()]) if self.hyperedges else 0,
            'avg_hyperedge_weight': np.mean([h.weight for h in self.hyperedges.values()]) if self.hyperedges else 0
        }
    
    def export_state(self) -> Dict[str, Any]:
        """
        Export hypergraph state for persistence.
        
        Returns:
            Dictionary with exportable state
        """
        nodes_data = {}
        for node_id, node in self.nodes.items():
            nodes_data[node_id] = {
                'content': node.content,
                'embedding': node.embedding.tolist(),
                'metadata': node.metadata,
                'hyperedges': list(node.hyperedges)
            }
        
        hyperedges_data = {}
        for edge_id, hyperedge in self.hyperedges.items():
            hyperedges_data[edge_id] = {
                'nodes': list(hyperedge.nodes),
                'edge_type': hyperedge.edge_type.value,
                'weight': hyperedge.weight,
                'metadata': hyperedge.metadata
            }
        
        return {
            'nodes': nodes_data,
            'hyperedges': hyperedges_data,
            'statistics': self.get_statistics()
        }
    
    def import_state(self, state: Dict[str, Any]):
        """
        Import hypergraph state from persistence.
        
        Args:
            state: Dictionary containing hypergraph state
        """
        # Import nodes
        if 'nodes' in state:
            for node_id, node_data in state['nodes'].items():
                self.add_node(
                    node_id=node_id,
                    content=node_data['content'],
                    embedding=np.array(node_data['embedding']),
                    metadata=node_data.get('metadata')
                )
        
        # Import hyperedges
        if 'hyperedges' in state:
            for edge_id, edge_data in state['hyperedges'].items():
                self.add_hyperedge(
                    edge_id=edge_id,
                    node_ids=edge_data['nodes'],
                    edge_type=HyperedgeType(edge_data['edge_type']),
                    weight=edge_data['weight'],
                    metadata=edge_data.get('metadata')
                )


# Test usage
if __name__ == "__main__":
    print("Hypergraph Memory Test")
    print("=" * 60)
    
    # Create hypergraph memory
    hg = HypergraphMemory()
    
    # Test 1: Add nodes
    print("\n1. Adding nodes...")
    hg.add_node("node1", "Artificial Intelligence")
    hg.add_node("node2", "Machine Learning")
    hg.add_node("node3", "Neural Networks")
    hg.add_node("node4", "Deep Learning")
    hg.add_node("node5", "Natural Language Processing")
    hg.add_node("node6", "Computer Vision")
    print(f"   Added {len(hg.nodes)} nodes")
    
    # Test 2: Add hyperedges
    print("\n2. Adding hyperedges...")
    hg.add_hyperedge(
        "edge1",
        ["node1", "node2", "node3"],
        HyperedgeType.HIERARCHICAL,
        weight=0.9
    )
    hg.add_hyperedge(
        "edge2",
        ["node3", "node4", "node5", "node6"],
        HyperedgeType.ASSOCIATIVE,
        weight=0.8
    )
    hg.add_hyperedge(
        "edge3",
        ["node2", "node5"],
        HyperedgeType.SEMANTIC,
        weight=0.7
    )
    print(f"   Added {len(hg.hyperedges)} hyperedges")
    
    # Test 3: Find connected nodes
    print("\n3. Finding connected nodes...")
    connected = hg.find_connected_nodes("node1", max_depth=2)
    for depth, nodes in connected.items():
        print(f"   Depth {depth}: {len(nodes)} nodes")
    
    # Test 4: Query hypergraph
    print("\n4. Querying hypergraph...")
    results = hg.query_hypergraph(["node1"], min_weight=0.5)
    print(f"   Found {len(results)} results")
    for result in results:
        print(f"   - {result['edge_type']}: {result['weight']:.2f} ({result['node_count']} nodes)")
    
    # Test 5: Discover patterns
    print("\n5. Discovering multi-dimensional patterns...")
    patterns = hg.discover_multidimensional_patterns(min_nodes=3, min_weight=0.7)
    print(f"   Found {len(patterns)} patterns")
    for pattern in patterns:
        print(f"   - {pattern['edge_type']}: {pattern['weight']:.2f} ({pattern['node_count']} nodes)")
    
    # Test 6: Get statistics
    print("\n6. Hypergraph statistics:")
    stats = hg.get_statistics()
    for k, v in stats.items():
        if k == 'edge_type_distribution':
            print(f"   {k}: {v}")
        else:
            print(f"   {k}: {v}")
    
    print("\n✅ Hypergraph Memory Test Complete")
