"""
Katz algorithm implementation for link prediction with improved eigenvalue estimation.

This module implements the Katz algorithm for link prediction, which
computes scores based on paths of varying lengths between nodes.
"""

import time
import networkx as nx
import scipy.sparse
import scipy.sparse.linalg
from collections import defaultdict, deque
import numpy as np
import random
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

        # Setup target tracking
        target_node_set = set(target_nodes) if target_nodes is not None else None
        reached_targets = set()

        if verbose:
            print(f"Starting BFS-like Katz computation from node {source_node}")
            print(f"Parameters: beta={beta}, max_depth={max_depth}, threshold={threshold}")
            # Add debug info about the node
            print(f"Source node degree: {graph.degree(source_node)}")
            if graph.degree(source_node) > 0:
                print(f"Source node has {len(list(graph.neighbors(source_node)))} neighbors")
            if target_nodes is not None:
                print(f"Computing scores for {len(target_node_set)} specific target nodes")

        # Iterative propagation until max depth or frontier becomes empty
        while current_frontier and depth < max_depth:
            depth += 1
            if verbose:
                print(f"Propagation step {depth}: frontier size = {len(current_frontier)}")

            # Initialize the next frontier
            next_frontier = defaultdict(float)

            # Add debug counters
            nodes_below_threshold = 0
            contributions_below_threshold = 0
            total_neighbors = 0

            # For each node in the current frontier
            for node, node_score in current_frontier.items():
                # Skip if the contribution is too small
                if node_score < threshold:
                    nodes_below_threshold += 1
                    if verbose and depth == 1:
                        print(f"  DEBUG: Skipping node {node} - score {node_score:.6f} below threshold {threshold}")
                    continue

                # Get neighbors of the current node
                neighbors = list(graph.neighbors(node))
                total_neighbors += len(neighbors)

                for neighbor in neighbors:
                    # Skip self-loops
                    if neighbor == source_node:
                        continue

                    # Get edge weight (all 1.0 in this case since the graph is unweighted)
                    edge_weight = 1.0

                    # Compute contribution to the neighbor
                    contribution = node_score * beta * edge_weight

                    # Debug output for first few neighbors at step 1
                    if depth == 1 and verbose and neighbors.index(neighbor) < 5:
                        print(
                            f"  DEBUG: Node {node} -> Neighbor {neighbor}: contribution={contribution:.6f}, threshold={threshold}")

                    # Skip insignificant contributions
                    if contribution <= threshold:
                        contributions_below_threshold += 1
                        if verbose and depth == 1 and neighbors.index(neighbor) < 5:
                            print(f"  DEBUG: Skipping contribution to {neighbor} - {contribution:.6f} <= {threshold}")
                        continue

                    # Add contribution to next_frontier
                    next_frontier[neighbor] += contribution

                    # Update the cumulative score for this neighbor
                    scores[neighbor] += contribution

                    # Track if we've reached a target node
                    if target_node_set is not None and neighbor in target_node_set:
                        if neighbor not in reached_targets:
                            reached_targets.add(neighbor)
                            if verbose:
                                print(f"  DEBUG: Reached target node {neighbor} with score {scores[neighbor]:.6f}")

            # Move to the next frontier
            current_frontier = next_frontier

            # Print detailed stats about this propagation step
            if verbose:
                if current_frontier:
                    max_val = max(current_frontier.values())
                    min_val = min(current_frontier.values())
                    print(f"  Propagation values: min={min_val:.6f}, max={max_val:.6f}")
                    print(f"  Nodes in next frontier: {len(current_frontier)}")
                    print(f"  Debug stats: {nodes_below_threshold} nodes below threshold, "
                          f"{contributions_below_threshold}/{total_neighbors} contributions below threshold")
                else:
                    print(f"  Frontier is empty. Terminating propagation.")
                    print(f"  Reason: {nodes_below_threshold} nodes had scores below threshold, "
                          f"{contributions_below_threshold}/{total_neighbors} contributions were below threshold")

        # Report on target node coverage
        if target_nodes is not None and verbose:
            print(f"Reached {len(reached_targets)} out of {len(target_node_set)} target nodes")
            if len(reached_targets) == 0:
                print("WARNING: No target nodes reached during propagation!")
                # FIXED: Safe distance checking - no more crashes
                for target in list(target_node_set)[:5]:
                    if target in graph and source_node in graph:
                        try:
                            shortest_path_length = nx.shortest_path_length(graph, source_node, target)
                            print(f"  Distance to target {target}: {shortest_path_length}")
                        except nx.NetworkXNoPath:
                            print(f"  No path to target {target}")
                    else:
                        print(f"  Target {target} not in graph")

        # If target_nodes is provided, return scores for ALL requested nodes (including zeros)
        if target_nodes is not None:
            filtered_scores = {}
            for node_id in target_nodes:
                # Return 0.0 for nodes that weren't reached or aren't in the graph
                filtered_scores[node_id] = scores.get(node_id, 0.0)

            if verbose:
                reached_count = sum(1 for score in filtered_scores.values() if score > 0)
                print(f"Filtered scores to {len(filtered_scores)} target nodes out of {len(scores)} reached nodes")
                print(f"Non-zero scores: {reached_count}/{len(filtered_scores)}")

            return filtered_scores

        return scores

    def optimize_parameters(self, graph, sample_size=1000, **kwargs):
        """
        Estimate an appropriate value for beta based on the graph structure.

        Beta should be < 1/λ_max where λ_max is the largest eigenvalue of the adjacency matrix.
        Uses smart sampling to create a connected subgraph for accurate eigenvalue estimation.

        Parameters:
        -----------
        graph : networkx.Graph
            The graph to optimize parameters for
        sample_size : int, optional
            Target number of nodes to sample for eigenvalue estimation
        **kwargs : dict
            Additional parameters for optimization including:
            - verbose: bool, whether to print verbose output
            - max_attempts: int, maximum sampling attempts
            - min_edges_ratio: float, minimum ratio of edges to nodes required

        Returns:
        --------
        dict
            Dictionary containing optimized parameters (including 'beta')
        """
        verbose = kwargs.get('verbose', False)
        max_attempts = kwargs.get('max_attempts', 3)
        min_edges_ratio = kwargs.get('min_edges_ratio', 1.0)  # Minimum avg degree of 2

        if verbose:
            print("Estimating optimal beta parameter with improved sampling...")

        # For small graphs, compute the exact largest eigenvalue
        if graph.number_of_nodes() <= 5000:
            try:
                if verbose:
                    print("Computing exact largest eigenvalue (graph is small enough)...")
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
                    print("Falling back to smart sampling approach...")

        # Smart sampling approach for large graphs
        for attempt in range(max_attempts):
            if verbose:
                print(f"Sampling attempt {attempt+1}/{max_attempts}...")

            # Sample using the improved method
            sampled_subgraph = self._smart_sample_subgraph(graph, sample_size, verbose=verbose)

            # Check if we have a valid subgraph
            if sampled_subgraph.number_of_nodes() < 2:
                if verbose:
                    print("Sampled subgraph is too small, trying again...")
                continue

            n_edges = sampled_subgraph.number_of_edges()
            n_nodes = sampled_subgraph.number_of_nodes()

            if n_edges < n_nodes * min_edges_ratio:
                if verbose:
                    print(f"Sampled subgraph has too few edges ({n_edges} edges for {n_nodes} nodes), trying again...")
                continue

            # Compute eigenvalue for the sampled subgraph
            try:
                if verbose:
                    print(f"Computing eigenvalue for subgraph with {n_nodes} nodes and {n_edges} edges...")

                A = scipy.sparse.csr_matrix(nx.adjacency_matrix(sampled_subgraph).astype(float))

                # Use a non-zero starting vector (all ones)
                v0 = np.ones(n_nodes)

                lambda_max = scipy.sparse.linalg.eigs(A, k=1, v0=v0, return_eigenvectors=False)[0].real
                beta = 0.9 / lambda_max

                if verbose:
                    print(f"Estimated largest eigenvalue: {lambda_max:.4f}")
                    print(f"Recommended beta: {beta:.6f}")

                return {"beta": min(beta, 0.01)}  # Cap at 0.01 for numerical stability

            except Exception as e:
                if verbose:
                    print(f"Error in eigenvalue computation: {e}")
                    print("Trying again with different sampling...")

        # If all attempts failed, fallback to a conservative value
        if verbose:
            print(f"All {max_attempts} sampling attempts failed. Using default beta = 0.005")

        return {"beta": 0.005}  # Default fallback

    def _smart_sample_subgraph(self, graph, target_size, verbose=False):
        """
        Create a smart sample of the graph that prioritizes connectivity.

        Uses a mix of high-degree seed nodes and BFS expansion to ensure
        the sampled subgraph is connected and representative.

        Parameters:
        -----------
        graph : networkx.Graph
            The original full graph
        target_size : int
            Target number of nodes to sample
        verbose : bool, optional
            Whether to print verbose output

        Returns:
        --------
        networkx.Graph
            A connected subgraph of the original graph
        """
        # Check if graph is too small to sample
        if graph.number_of_nodes() <= target_size:
            if verbose:
                print("Graph is smaller than target size, using entire graph")
            return graph

        # Step 1: Find high-degree nodes as seed points
        if verbose:
            print("Finding high-degree seed nodes...")

        # Get degrees for a sample of nodes (for efficiency)
        sample_for_degrees = random.sample(list(graph.nodes()), min(10000, graph.number_of_nodes()))
        degrees = {node: graph.degree(node) for node in sample_for_degrees}

        # Sort by degree and take top nodes as seeds
        num_seeds = min(5, len(degrees))
        seed_nodes = [node for node, _ in sorted(degrees.items(), key=lambda x: x[1], reverse=True)[:num_seeds]]

        if verbose:
            print(f"Selected {len(seed_nodes)} seed nodes with average degree " +
                  f"{np.mean([graph.degree(n) for n in seed_nodes]):.1f}")

        # Step 2: Expand from seeds using BFS to ensure connectivity
        sampled_nodes = set(seed_nodes)
        frontier = deque(seed_nodes)  # Use as queue for BFS
        visited = set(seed_nodes)

        # BFS expansion
        while frontier and len(sampled_nodes) < target_size * 0.7:  # Fill 70% with BFS
            current = frontier.popleft()

            # Add neighbors to frontier if not visited
            for neighbor in graph.neighbors(current):
                if neighbor not in visited:
                    visited.add(neighbor)
                    sampled_nodes.add(neighbor)
                    frontier.append(neighbor)

                    if len(sampled_nodes) >= target_size * 0.7:
                        break

        # Step 3: If we still need more nodes, add using degree-weighted sampling
        if len(sampled_nodes) < target_size and graph.number_of_nodes() > len(sampled_nodes):
            remaining_nodes = list(set(graph.nodes()) - sampled_nodes)

            # Calculate degrees for remaining nodes that are connected to our sample
            # This ensures we maintain connectivity
            border_nodes = []
            border_weights = []

            for node in remaining_nodes:
                # Check if node is connected to our current sample
                neighbors = set(graph.neighbors(node))
                connection_count = len(neighbors.intersection(sampled_nodes))

                if connection_count > 0:
                    border_nodes.append(node)
                    # Weight by both degree and connections to sample
                    border_weights.append(connection_count * graph.degree(node))

            if border_nodes:
                # Normalize weights
                total_weight = sum(border_weights)
                if total_weight > 0:
                    probs = [w/total_weight for w in border_weights]

                    # Sample additional nodes
                    num_additional = min(target_size - len(sampled_nodes), len(border_nodes))
                    additional_nodes = np.random.choice(
                        border_nodes,
                        size=num_additional,
                        replace=False,
                        p=probs
                    )

                    sampled_nodes.update(additional_nodes)

        # Create the subgraph from sampled nodes
        subgraph = graph.subgraph(sampled_nodes)

        # Get largest connected component if not connected
        if not nx.is_connected(subgraph) and subgraph.number_of_nodes() > 0:
            largest_cc = max(nx.connected_components(subgraph), key=len)
            subgraph = subgraph.subgraph(largest_cc)

        if verbose:
            print(f"Final sampled subgraph has {subgraph.number_of_nodes()} nodes and " +
                  f"{subgraph.number_of_edges()} edges")

        return subgraph