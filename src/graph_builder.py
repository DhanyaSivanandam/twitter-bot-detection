import torch
import numpy as np
from sklearn.neighbors import kneighbors_graph


def build_knn_graph(X, k=10):
    knn_graph = kneighbors_graph(X, k, mode='connectivity', include_self=True)
    row, col = knn_graph.nonzero()
    edges = np.vstack((row, col))
    edge_index = torch.from_numpy(edges).long()
    return edge_index