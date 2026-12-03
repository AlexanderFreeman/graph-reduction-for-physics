"""Two-point flux discretisation of single-phase Darcy flow on a Voronoi mesh.

Face transmissibility between cells i and j (harmonic mean of the cell permeabilities):

    T_ij = 2 K_i K_j e_ij / ((K_i + K_j) h_ij),

e_ij = length of the shared Voronoi face, h_ij = distance between the cell centres.

T_ij is zero where the denominator is zero.
"""
import torch

def centre_distance(points, edge_index):
    return torch.norm(points[edge_index[0]] - points[edge_index[1]], dim=1)


def transmissibility(K, face_length, distance, edge_index, dt=None):
    """T_ij for every edge; with dt given, T_ij * dt (the form used by the time stepper)."""
    k_i, k_j = K[edge_index[0]], K[edge_index[1]]
    numerator = 2 * k_i * k_j * face_length
    if dt is not None:
        numerator = numerator * dt
    denominator = (k_i + k_j) * distance
    positive = denominator > 0
    return torch.where(positive, numerator / torch.where(positive, denominator, torch.ones_like(denominator)),
                       torch.zeros_like(numerator))
