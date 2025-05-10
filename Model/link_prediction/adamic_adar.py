"""
Adamic-Adar algorithm implementation for link prediction.

This module implements the Adamic-Adar index for link prediction, which 
gives higher scores to node pairs that share neighbors with low degrees.
"""

import math
import numpy as np
from collections import defaultdict
import networkx as nx
from .base import LinkPredictor

class AdamicAdarPredictor(LinkPredictor):
    """
    Implementation of the Adamic-Adar algorithm for link prediction.
    
    The Adamic-Adar index gives higher weight to common neighbors that have
    fewer connections, based on the intuition that rare connections are more
    significant than common ones.
    """
    
    def __init__(self, min_degree=2, verbose=False, **kwargs):
        """
        Initialize the Adamic-Adar predictor with given parameters.
        
        Parameters:
        -----------
        min_degree : int, optional
            Minimum degree required for a common neighbor to contribute (default: 2)
        verbose : bool, optional
            Whether to print verbose output (default: False)
        **kwargs : dict
            Additional parameters that might be passed but not explicitly defined
        """
        self.min_degree = min_degree
        self.verbose = verbose
        
        # Store any additional parameters that might be passed
        for key, value in kwargs.items():
            setattr(self, key, value)
    
    def predict_links(self, graph, source_node, target_nodes=None, **kwargs):
        """
        Compute Adamic-Adar scores from source_node to other nodes.
        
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
            Dictionary mapping target nodes to Adamic-Adar scores
        """
        # Override instance attributes if provided in kwargs
        min_degree = kwargs.get('min_degree', self.min_degree)
        verbose = kwargs.get('verbose', self.verbose)
        
        # Initialize score dictionary
        scores = defaultdict(float)
        
        # Check if source_node exists in the graph
        if source_node not in graph:
            if verbose:
                print(f"Source node {source_node} not found in graph")
            return scores
        
        # Get neighbors of the source node
        neighbors_source = set(graph.neighbors(source_node))
        
        if verbose:
            print(f"Computing Adamic-Adar scores for source node {source_node}")
            print(f"Source node has {len(neighbors_source)} neighbors")
        
        # If target_nodes is specified, only compute scores for those nodes
        if target_nodes is not None:
            nodes_to_process = target_nodes
            if verbose:
                print(f"Computing scores for {len(target_nodes)} specific target nodes")
        else:
            # Otherwise, compute scores for all nodes (except source and its neighbors)
            nodes_to_process = set(graph.nodes()) - {source_node} - neighbors_source
            if verbose:
                print(f"Computing scores for all {len(nodes_to_process)} potential targets")
        
        # Calculate Adamic-Adar scores for each target node
        for target_node in nodes_to_process:
            # Skip if target node doesn't exist
            if target_node not in graph:
                continue
                
            # Skip self-loops
            if target_node == source_node:
                continue
                
            # Get neighbors of the target node
            neighbors_target = set(graph.neighbors(target_node))
            
            # Find common neighbors
            common_neighbors = neighbors_source.intersection(neighbors_target)
            
            # If no common neighbors, score is 0
            if not common_neighbors:
                scores[target_node] = 0.0
                continue
            
            # Calculate Adamic-Adar sum
            adamic_adar_sum = 0.0
            for common_neighbor in common_neighbors:
                degree = graph.degree(common_neighbor)
                
                # Only include common neighbors with degree >= min_degree
                if degree >= min_degree:
                    # Use natural logarithm (ln) for the denominator
                    # The formula is technically 1/log(degree), where log is typically natural log in academic papers
                    adamic_adar_sum += 1.0 / math.log(degree)
            
            scores[target_node] = adamic_adar_sum
        
        # If verbose, print some statistics about the scores
        if verbose and scores:
            non_zero_scores = [s for s in scores.values() if s > 0]
            if non_zero_scores:
                print(f"Non-zero scores: {len(non_zero_scores)}/{len(scores)}")
                print(f"Score statistics: min={min(non_zero_scores):.6f}, max={max(non_zero_scores):.6f}, "
                      f"avg={sum(non_zero_scores)/len(non_zero_scores):.6f}")
            else:
                print("No non-zero scores found")
        
        return scores
    
    def optimize_parameters(self, graph, **kwargs):
        """
        Optimize parameters for the Adamic-Adar algorithm.
        
        For Adamic-Adar, there aren't many parameters to optimize, but this
        method is required by the LinkPredictor interface.
        
        Parameters:
        -----------
        graph : networkx.Graph
            The graph to optimize parameters for
        **kwargs : dict
            Additional parameters for optimization
            
        Returns:
        --------
        dict
            Dictionary containing optimized parameters
        """
        verbose = kwargs.get('verbose', self.verbose)
        
        if verbose:
            print("Analyzing graph for Adamic-Adar parameter optimization")
        
        # Calculate degree distribution
        degrees = [d for _, d in graph.degree()]
        
        if not degrees:
            return {"min_degree": 2}  # Default
        
        # Calculate median degree
        median_degree = np.median(degrees)
        
        # The min_degree parameter should be low enough to allow meaningful contributions
        # but high enough to avoid division by very small numbers
        if median_degree <= 3:
            min_degree = 2  # Default for sparse graphs
        else:
            # For denser graphs, we can set a higher threshold
            min_degree = max(2, int(median_degree / 3))
        
        if verbose:
            print(f"Graph degree statistics: min={min(degrees)}, max={max(degrees)}, median={median_degree}")
            print(f"Recommended min_degree: {min_degree}")
        
        return {"min_degree": min_degree}
    
    def calculate_social_score(self, graph, user_id, event_attendees, **kwargs):
        """
        Calculate the social score for a user and an event.
        
        This is a specialized method for event recommendation that computes
        the sum of Adamic-Adar scores between a user and all attendees of an event.
        
        Parameters:
        -----------
        graph : networkx.Graph
            The social network graph
        user_id : node
            The user ID to calculate the score for
        event_attendees : list or set
            List of user IDs attending the event
        **kwargs : dict
            Additional parameters
            
        Returns:
        --------
        float
            Total Adamic-Adar score for the user-event pair
        """
        verbose = kwargs.get('verbose', self.verbose)
        
        if not event_attendees:
            return 0.0
        
        # Compute Adamic-Adar scores for the user to all event attendees
        attendee_scores = self.predict_links(graph, user_id, target_nodes=event_attendees, **kwargs)
        
        # Sum up the scores
        total_score = sum(attendee_scores.values())
        
        if verbose:
            print(f"Social score for user {user_id} and event with {len(event_attendees)} attendees: {total_score:.6f}")
        
        return total_score
    
    @staticmethod
    def normalize_scores(scores, method="minmax"):
        """
        Normalize a dictionary of scores.
        
        Parameters:
        -----------
        scores : dict
            Dictionary mapping items to scores
        method : str, optional
            Normalization method ('minmax' or 'zscore')
            
        Returns:
        --------
        dict
            Dictionary mapping items to normalized scores
        """
        if not scores:
            return {}
        
        score_values = list(scores.values())
        
        if len(set(score_values)) <= 1:
            # All scores are the same, return 0.5 for each
            return {item: 0.5 for item in scores}
        
        if method == "minmax":
            min_score = min(score_values)
            max_score = max(score_values)
            range_score = max_score - min_score
            
            # Min-max normalization
            return {item: (score - min_score) / range_score for item, score in scores.items()}
            
        elif method == "zscore":
            mean_score = sum(score_values) / len(score_values)
            std_score = (sum((s - mean_score) ** 2 for s in score_values) / len(score_values)) ** 0.5
            
            if std_score == 0:
                return {item: 0.5 for item in scores}
            
            # Z-score normalization
            return {item: (score - mean_score) / std_score for item, score in scores.items()}
        
        else:
            raise ValueError(f"Unknown normalization method: {method}")