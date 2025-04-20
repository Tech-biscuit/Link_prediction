"""
Katz algorithm implementation for link prediction.

This module implements the Katz algorithm for link prediction, which
computes scores based on paths of varying lengths between nodes.
"""

import time
import networkx as nx  # Added missing import
import scipy.sparse  # Added missing import
import scipy.sparse.linalg  # Added explicit import
from collections import defaultdict
import numpy as np
from .base import LinkPredictor


class KatzPredictor(LinkPredictor):
    """
    Implementation of the Katz algorithm for link prediction.

    The Katz measure computes a score between two nodes by summing over paths
    of different lengths, with longer paths contributing less to the score.
    This implementation uses a breadth-first search approach to efficiently
    compute approximate Katz scores.
    """

    def __init__(self, beta=0.005, max_depth=3, threshold=1e-4):
        """
        Initialize the Katz predictor with given parameters.

        Parameters:
        -----------
        beta : float, optional
            Damping factor (default: 0.005)
            Must be < 1/λ_max where λ_max is the largest eigenvalue of the adjacency matrix
        max_depth : int, optional
            Maximum number of hops to explore (default: 3)
        threshold : float, optional
            Minimum contribution threshold for propagation (default: 1e-4)
        """
        self.beta = beta
        self.max_depth = max_depth
        self.threshold = threshold

    def predict_links(self, graph, source_node, target_nodes=None, **kwargs):
        """
        Compute approximate Katz scores from source_node to other nodes using a BFS-like approach.

        Parameters:
        -----------
        graph : networkx.Graph
            The graph containing the nodes
        source_node : node
            The source node for prediction
        target_nodes : list or set, optional
            If provided, only predict links to these nodes
        **kwargs : dict
            Additional parameters (overrides instance attributes)

        Returns:
        --------
        dict
            Dictionary mapping target nodes to Katz scores
        """
        # Override instance attributes if provided in kwargs
        beta = kwargs.get('beta', self.beta)
        max_depth = kwargs.get('max_depth', self.max_depth)
        threshold = kwargs.get('threshold', self.threshold)
        verbose = kwargs.get('verbose', False)

        # Initialize score dictionary for all nodes
        scores = defaultdict(float)

        # Check if source_node exists in the graph
        if source_node not in graph:
            if verbose:
                print(f"Source node {source_node} not found in graph")
            return scores

        # Initialize the current frontier with just the source node
        current_frontier = {source_node: 1.0}

        # Initialize depth counter
        depth = 0

        if verbose:
            print(f"Starting BFS-like Katz computation from node {source_node}")
            print(f"Parameters: beta={beta}, max_depth={max_depth}, threshold={threshold}")
            # Add debug info about the node
            print(f"Source node degree: {graph.degree(source_node)}")
            if graph.degree(source_node) > 0:
                print(f"Source node has {len(list(graph.neighbors(source_node)))} neighbors")

        # Iterative propagation until max depth or frontier becomes empty
        while current_frontier and depth < max_depth:
            depth += 1
            if verbose:
                print(f"Propagation step {depth}: frontier size = {len(current_frontier)}")

            # Initialize the next frontier
            next_frontier = defaultdict(float)

            # For each node in the current frontier
            for node, node_score in current_frontier.items():
                # Skip if the contribution is too small
                if node_score < threshold:
                    continue

                # Get neighbors of the current node
                for neighbor in graph.neighbors(node):
                    # Skip self-loops
                    if neighbor == source_node:
                        continue

                    # Get edge weight (all 1.0 in this case since the graph is unweighted)
                    edge_weight = 1.0

                    # Compute contribution to the neighbor
                    contribution = node_score * beta * edge_weight

                    # Skip insignificant contributions
                    if contribution < threshold:
                        continue

                    # Add contribution to next_frontier
                    next_frontier[neighbor] += contribution

                    # Update the cumulative score for this neighbor
                    scores[neighbor] += contribution

            # Move to the next frontier
            current_frontier = next_frontier

            # Print stats about this propagation step
            if verbose and current_frontier:
                max_val = max(current_frontier.values()) if current_frontier else 0
                min_val = min(current_frontier.values()) if current_frontier else 0
                print(f"  Propagation values: min={min_val:.6f}, max={max_val:.6f}")
                print(f"  Nodes in next frontier: {len(current_frontier)}")
            elif verbose:
                print("  Frontier is empty. Terminating propagation.")

        # If target_nodes is provided, filter scores to only include those nodes
        if target_nodes is not None:
            filtered_scores = {node_id: score for node_id, score in scores.items() if node_id in target_nodes}
            if verbose:
                print(f"Filtered scores to {len(filtered_scores)} target nodes out of {len(scores)} reached nodes")
            return filtered_scores

        return scores

    def optimize_parameters(self, graph, sample_size=1000, **kwargs):
        """
        Estimate an appropriate value for beta based on the graph structure.

        Beta should be < 1/λ_max where λ_max is the largest eigenvalue of the adjacency matrix.
        For large graphs, we estimate this using power iteration on a sample.

        Parameters:
        -----------
        graph : networkx.Graph
            The graph to optimize parameters for
        sample_size : int, optional
            Number of nodes to sample for eigenvalue estimation
        **kwargs : dict
            Additional parameters for optimization

        Returns:
        --------
        dict
            Dictionary containing optimized parameters (including 'beta')
        """
        verbose = kwargs.get('verbose', False)

        if verbose:
            print("Estimating optimal beta parameter...")

        # For small graphs, compute the exact largest eigenvalue
        if graph.number_of_nodes() <= 5000:
            try:
                if verbose:
                    print("Computing exact largest eigenvalue...")
                A = scipy.sparse.csr_matrix(nx.adjacency_matrix(graph).astype(float))
                lambda_max = scipy.sparse.linalg.eigs(A, k=1, return_eigenvectors=False)[0].real
                beta = 0.9 / lambda_max  # Set beta to 90% of the theoretical maximum

                if verbose:
                    print(f"Largest eigenvalue: {lambda_max:.4f}")
                    print(f"Recommended beta: {beta:.6f}")

                return {"beta": min(beta, 0.01)}  # Cap at 0.01 for numerical stability
            except Exception as e:
                if verbose:
                    print(f"Error computing exact eigenvalue: {e}")
                    print("Falling back to estimation...")

        # For large graphs, use a more efficient sampling method
        if verbose:
            print(f"Estimating using a sample of {sample_size} nodes...")

        # OPTIMIZED: Sample nodes more efficiently
        nodes = list(graph.nodes())

        # For very large graphs, use uniform sampling instead of degree-weighted
        # to avoid memory issues
        if graph.number_of_nodes() > 1000000:
            if verbose:
                print("Using uniform sampling due to large graph size")
            sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), replace=False)
        else:
            # Efficient degree-based sampling
            degrees = dict(graph.degree())
            total_degree = sum(degrees.values())  # Calculate sum only once

            if total_degree > 0:
                # Sample with replacement and then deduplicate to handle potential duplicates
                # This is more memory efficient than creating a probability list for all nodes
                sampled = []
                while len(sampled) < min(sample_size, len(nodes)):
                    # Sample one node at a time with probability proportional to degree
                    idx = np.random.randint(0, len(nodes))
                    node = nodes[idx]
                    if np.random.random() < degrees[node] / (2 * total_degree / len(nodes)):
                        if node not in sampled:
                            sampled.append(node)
                sample_nodes = sampled
            else:
                # Fallback to uniform sampling if all degrees are zero
                sample_nodes = np.random.choice(nodes, size=min(sample_size, len(nodes)), replace=False)

        if verbose:
            print(f"Sampled {len(sample_nodes)} nodes")

        # Create a subgraph with the sampled nodes
        graph_sample = graph.subgraph(sample_nodes)

        try:
            # Compute eigenvalue for the sample
            A = scipy.sparse.csr_matrix(nx.adjacency_matrix(graph_sample).astype(float))
            lambda_max = scipy.sparse.linalg.eigs(A, k=1, return_eigenvectors=False)[0].real
            beta = 0.9 / lambda_max

            if verbose:
                print(f"Estimated largest eigenvalue: {lambda_max:.4f}")
                print(f"Recommended beta: {beta:.6f}")

            return {"beta": min(beta, 0.01)}  # Cap at 0.01 for numerical stability
        except Exception as e:
            if verbose:
                print(f"Error in eigenvalue estimation: {e}")
                print("Using default beta = 0.005")

            return {"beta": 0.005}  # Default fallback