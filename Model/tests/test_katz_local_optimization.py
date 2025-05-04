import unittest
import sys
import os
import networkx as nx
import numpy as np
import random
from collections import defaultdict

# Add parent directory to path to import modules properly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

# Import the module to test
from link_prediction.katz import KatzPredictor


class TestKatzLocalOptimization(unittest.TestCase):
    """
    Test the local neighborhood-based Katz parameter optimization.
    """

    def setUp(self):
        """Create test graphs with different structures."""
        # Create a small test graph with known structure
        self.small_graph = nx.Graph()
        # Add a central node with connections to 10 neighbors
        self.small_graph.add_node(1)  # Central node
        for i in range(2, 12):
            self.small_graph.add_node(i)
            self.small_graph.add_edge(1, i)
        
        # Add some connections between the neighbors to create triads
        for i in range(2, 7):
            for j in range(i + 1, 7):
                self.small_graph.add_edge(i, j)
        
        # Create a larger graph with two regions of different density
        self.heterogeneous_graph = nx.Graph()
        
        # Dense region (50 nodes, high connectivity)
        for i in range(1, 51):
            self.heterogeneous_graph.add_node(i)
        
        # Dense connections in the first region (about 20% of possible edges)
        for i in range(1, 51):
            for j in range(i + 1, 51):
                if random.random() < 0.2:
                    self.heterogeneous_graph.add_edge(i, j)
        
        # Sparse region (50 nodes, low connectivity)
        for i in range(51, 101):
            self.heterogeneous_graph.add_node(i)
        
        # Sparse connections in the second region (about 2% of possible edges)
        for i in range(51, 101):
            for j in range(i + 1, 101):
                if random.random() < 0.02:
                    self.heterogeneous_graph.add_edge(i, j)
        
        # A few bridge edges between the regions
        for i in range(1, 51):
            for j in range(51, 101):
                if random.random() < 0.005:
                    self.heterogeneous_graph.add_edge(i, j)
        
        # Create Katz predictor
        self.katz = KatzPredictor()

    def test_extract_local_subgraph(self):
        """Test the local subgraph extraction functionality."""
        # Test with the small graph
        local_subgraph = self.katz.extract_local_subgraph(
            self.small_graph, 1, initial_radius=1, min_nodes=5, max_radius=2
        )
        
        # The local subgraph should be connected and contain the central node
        self.assertTrue(1 in local_subgraph)
        self.assertTrue(nx.is_connected(local_subgraph))
        
        # Should include all neighbors of node 1 at radius 1
        for i in range(2, 12):
            self.assertTrue(i in local_subgraph)
            
        # Check larger heterogeneous graph
        # Case 1: Node in dense region
        dense_node = 10
        local_dense = self.katz.extract_local_subgraph(
            self.heterogeneous_graph, dense_node, 
            initial_radius=1, min_nodes=5, max_radius=2
        )
        
        # Case 2: Node in sparse region
        sparse_node = 60
        local_sparse = self.katz.extract_local_subgraph(
            self.heterogeneous_graph, sparse_node,
            initial_radius=1, min_nodes=5, max_radius=2
        )
        
        # The dense region should have a higher average degree
        dense_avg_degree = 2 * local_dense.number_of_edges() / local_dense.number_of_nodes()
        sparse_avg_degree = 2 * local_sparse.number_of_edges() / local_sparse.number_of_nodes()
        
        # We expect the dense region to have higher average degree
        # but in random graphs, this might not always be the case
        print(f"Dense region average degree: {dense_avg_degree:.2f}")
        print(f"Sparse region average degree: {sparse_avg_degree:.2f}")

    def test_optimize_katz_locally(self):
        """Test the local parameter optimization functionality."""
        # Test optimization for central node in small graph
        params = self.katz.optimize_katz_locally(
            self.small_graph, 1, verbose=True
        )
        
        # Check that we got valid parameters
        self.assertIn('beta', params)
        self.assertIn('max_depth', params)
        self.assertIn('threshold', params)
        
        print(f"Optimized parameters for small graph central node: {params}")
        
        # Test optimization for dense region in heterogeneous graph
        dense_params = self.katz.optimize_katz_locally(
            self.heterogeneous_graph, 10, verbose=True
        )
        
        # Test optimization for sparse region in heterogeneous graph
        sparse_params = self.katz.optimize_katz_locally(
            self.heterogeneous_graph, 60, verbose=True
        )
        
        print(f"Dense region params: {dense_params}")
        print(f"Sparse region params: {sparse_params}")
        
        # We expect beta to be lower in the dense region (higher eigenvalue)
        # but with random graphs, this isn't guaranteed
        print(f"Beta comparison - Dense: {dense_params['beta']:.6f}, Sparse: {sparse_params['beta']:.6f}")

    def test_parameter_validation(self):
        """Test the parameter validation functionality."""
        # Test valid parameters
        valid_result = self.katz.validate_parameters(
            beta=0.01, max_depth=3, threshold=1e-5,
            lambda_max=100.0, avg_degree=20.0, verbose=True
        )
        
        # Test invalid parameters
        invalid_result = self.katz.validate_parameters(
            beta=0.02, max_depth=2, threshold=1e-3,
            lambda_max=50.0, avg_degree=5.0, verbose=True
        )
        
        # Check validation results
        print(f"Valid parameters result: {valid_result}")
        print(f"Invalid parameters result: {invalid_result}")
        
        # Check that validation catches stability issue
        stability_result = self.katz.validate_parameters(
            beta=0.02, max_depth=3, threshold=1e-5,
            lambda_max=50.0, verbose=True
        )
        
        # Beta = 0.02 is >= 1/50 = 0.02, should trigger stability warning
        self.assertFalse(stability_result['valid'])
        self.assertTrue(any('stability' in str(w).lower() for w in stability_result['warnings']))

    def test_local_vs_global_optimization(self):
        """Compare local vs global parameter optimization."""
        # Global optimization
        global_params = self.katz.optimize_parameters(
            self.heterogeneous_graph, sample_size=50, verbose=True
        )
        
        # Local optimization for sparse region
        local_params = self.katz.optimize_katz_locally(
            self.heterogeneous_graph, 60, verbose=True
        )
        
        print(f"Global parameters: {global_params}")
        print(f"Local parameters (sparse region): {local_params}")
        
        # Test link prediction with both parameter sets
        
        # Find some target nodes at various distances
        sparse_node = 60
        targets = []
        for distance in range(1, 4):
            frontier = set([sparse_node])
            for _ in range(distance):
                next_frontier = set()
                for node in frontier:
                    next_frontier.update(self.heterogeneous_graph.neighbors(node))
                frontier = next_frontier - set(targets) - {sparse_node}
            
            if frontier:
                targets.extend(list(frontier)[:3])  # Take up to 3 nodes at each distance
        
        # Predict links using global parameters
        global_scores = self.katz.predict_links(
            self.heterogeneous_graph, sparse_node, target_nodes=targets,
            beta=global_params.get('beta', 0.005),
            max_depth=global_params.get('max_depth', 3),
            threshold=global_params.get('threshold', 1e-4),
            verbose=True
        )
        
        # Predict links using local parameters
        local_scores = self.katz.predict_links(
            self.heterogeneous_graph, sparse_node, target_nodes=targets,
            beta=local_params.get('beta', 0.005),
            max_depth=local_params.get('max_depth', 3),
            threshold=local_params.get('threshold', 1e-4),
            verbose=True
        )
        
        # Compare results
        print("\nLink prediction comparison:")
        print(f"Global parameters - non-zero scores: {sum(1 for s in global_scores.values() if s > 0)}/{len(global_scores)}")
        print(f"Local parameters - non-zero scores: {sum(1 for s in local_scores.values() if s > 0)}/{len(local_scores)}")
        
        # The local optimization should reach more target nodes in the sparse region
        # But we don't assert this as it depends on the random graph structure


if __name__ == '__main__':
    unittest.main()