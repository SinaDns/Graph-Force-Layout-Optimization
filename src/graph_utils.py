import numpy as np
import networkx as nx

def get_petersen_graph_edges():
    """
    Returns the list of edges for the Petersen graph.
    Vertices are 0-9.
    """
    edges = [
        (0, 1), (0, 4), (0, 5),
        (1, 2), (1, 6),
        (2, 3), (2, 7),
        (3, 4), (3, 8),
        (4, 9),
        (5, 7), (5, 8),
        (6, 8), (6, 9),
        (7, 9)
    ]
    return edges

def get_random_layout(n, dim=2, seed=None):
    """
    Generates a random initial layout for n nodes in dim dimensions.
    Returns flattened array of shape (n * dim,).
    """
    if seed is not None:
        np.random.seed(seed)
    return np.random.rand(n * dim)
