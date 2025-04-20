"""
Link prediction algorithms for social network analysis.

This package provides implementations of various link prediction algorithms
based on the survey of techniques in graph-based recommendation systems.
"""

from .katz import KatzPredictor
# Import other predictors as they're implemented:
# from .adamic_adar import AdamicAdarPredictor
# from .jaccard import JaccardPredictor
# from .common_neighbors import CommonNeighborsPredictor


def get_link_predictor(algorithm="katz", **kwargs):
    """
    Factory function to get the appropriate link predictor.

    Parameters:
    -----------
    algorithm : str
        Name of the algorithm to use. Current options:
        - "katz": Katz measure for link prediction

    **kwargs : dict
        Parameters to pass to the predictor constructor

    Returns:
    --------
    LinkPredictor
        Configured link predictor instance

    Raises:
    -------
    ValueError
        If the requested algorithm is not supported
    """
    if algorithm.lower() == "katz":
        return KatzPredictor(**kwargs)
    # Add other algorithms as they're implemented
    # elif algorithm.lower() == "adamic_adar":
    #     return AdamicAdarPredictor(**kwargs)
    # elif algorithm.lower() == "jaccard":
    #     return JaccardPredictor(**kwargs)
    # elif algorithm.lower() == "common_neighbors":
    #     return CommonNeighborsPredictor(**kwargs)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}. "
                         f"Supported algorithms are: katz")