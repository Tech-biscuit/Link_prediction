"""
Base classes for link prediction algorithms.

This module defines the abstract interfaces that all link prediction
algorithms must implement.
"""

class LinkPredictor:
    """
    Base class for all link prediction algorithms.
    
    All link prediction algorithms should inherit from this class
    and implement its methods.
    """
    
    def predict_links(self, graph, source_node, target_nodes=None, **kwargs):
        """
        Predict likelihood of links between source_node and other nodes.
        
        Parameters:
        -----------
        graph : networkx.Graph
            The graph containing the nodes
        source_node : node
            The source node for prediction
        target_nodes : list or set, optional
            If provided, only predict links to these nodes
            
        Returns:
        --------
        dict
            Dictionary mapping target nodes to scores
        """
        raise NotImplementedError
        
    def optimize_parameters(self, graph, **kwargs):
        """
        Optimize algorithm parameters for the given graph.
        
        Parameters:
        -----------
        graph : networkx.Graph
            The graph to optimize parameters for
        **kwargs : dict
            Additional parameters for optimization process
            
        Returns:
        --------
        dict
            Dictionary of optimized parameters
        """
        raise NotImplementedError
