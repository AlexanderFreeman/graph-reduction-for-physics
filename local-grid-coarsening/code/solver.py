"""Implicit Euler time stepping of the pressure equation

    V_i (p_i^{n+1} - p_i^n) / dt = sum_j T_ij (p_j^{n+1} - p_i^{n+1}) + w_i (p_bhp - p_i^{n+1}),

w_i = 1 in a well cell, 0 elsewhere. The matrix is the same at every step and is factorised once: dense LU
for the coarse model (differentiable, also on GPU), sparse LU (scipy, CPU, no gradient) for the fine model.

Gradient of the coarse model (ImplicitSolver(adjoint=True), the default): the backward pass solves the
adjoint system A^T lambda_s = dL/dp_{s+1} + V lambda_{s+1} with the same LU factors and returns dL/dA on the
non-zeros only, dL/dA_ij = -sum_s lambda_s,i p_{s+1},j. adjoint=False: autograd through the dense
factorisation (same gradient up to rounding, O(k^3) more work).
"""
import numpy as np
import scipy.sparse
import scipy.sparse.linalg
import torch
from torch_geometric.utils import to_undirected

from physics import transmissibility


class ImplicitSolver:
    def __init__(self, dtype=torch.float32, adjoint=True):
        self.dtype = dtype
        self.adjoint = adjoint

    def factorise(self, V, T_dt, edge_index, w, dt):
        """V: cell volumes; T_dt: dt * transmissibility per edge (one direction is enough)."""
        A = system_matrix(V, T_dt, edge_index, w, dt).to_dense().to(self.dtype)
        self.lu, self.pivots = torch.linalg.lu_factor(A)

    def step(self, p, V, w, p_bhp, dt):
        rhs = V * p + dt * w * p_bhp
        return torch.linalg.lu_solve(self.lu, self.pivots, rhs.to(self.dtype)).to(p.dtype)


class _AdjointRollOut(torch.autograd.Function):
    """History of the rows `keep` of p_{s+1} = A^{-1} (V p_s + c), s = 0..n_steps-1, with the adjoint
    backward pass. A is given by the indices and values of a coalesced sparse matrix; c = dt w p_bhp.
    The forward pass performs the same operations as ImplicitSolver.factorise/step + roll_out."""

    @staticmethod
    def forward(ctx, values, V, c, p0, indices, n_steps, keep, dtype):
        n = V.size(0)
        A = torch.sparse_coo_tensor(indices, values, size=(n, n), device=values.device).to_dense().to(dtype)
        lu, pivots = torch.linalg.lu_factor(A)
        p = p0
        states = [p]
        history = torch.zeros((len(keep), n_steps), device=p0.device)
        for step in range(n_steps):
            rhs = V * p + c
            p = torch.linalg.lu_solve(lu, pivots, rhs.to(dtype)).to(p.dtype)
            states.append(p)
            history[:, step] = p[keep].squeeze()
        ctx.save_for_backward(values, V, indices, lu, pivots, torch.cat(states, dim=1))
        ctx.keep, ctx.dtype = keep, dtype
        return history

    @staticmethod
    def backward(ctx, grad_history):
        values, V, indices, lu, pivots, P = ctx.saved_tensors      # P: [n, n_steps + 1], P[:, s] = p_s
        keep = torch.as_tensor(ctx.keep, dtype=torch.long, device=P.device)
        n, n_steps = P.size(0), P.size(1) - 1
        grad_history = grad_history.to(P.dtype)
        lam = torch.zeros((n, n_steps), dtype=P.dtype, device=P.device)   # lam[:, s] = lambda_s
        carry = torch.zeros((n, 1), dtype=P.dtype, device=P.device)
        for s in range(n_steps - 1, -1, -1):
            g = carry.clone()
            g.index_add_(0, keep, grad_history[:, s:s + 1])
            ls = torch.linalg.lu_solve(lu, pivots, g.to(ctx.dtype), adjoint=True).to(P.dtype)
            lam[:, s:s + 1] = ls
            carry = V * ls
        row, col = indices
        grad_values = grad_V = grad_c = grad_p0 = None
        if ctx.needs_input_grad[0]:
            grad_values = -(lam[row] * P[col, 1:]).sum(dim=1).to(values.dtype)
        if ctx.needs_input_grad[1]:
            grad_V = (lam * P[:, :-1]).sum(dim=1, keepdim=True).to(V.dtype)
        if ctx.needs_input_grad[2]:
            grad_c = lam.sum(dim=1, keepdim=True)
        if ctx.needs_input_grad[3]:
            grad_p0 = V * lam[:, :1]
        return grad_values, grad_V, grad_c, grad_p0, None, None, None, None


class SparseSolver:
    """The same scheme in float64 with a sparse LU (scipy SuperLU) on the CPU; no gradient. For the
    fine model, where the dense matrix would be too large."""

    def factorise(self, V, T_dt, edge_index, w, dt):
        A = system_matrix(V, T_dt, edge_index, w, dt).detach().cpu().double()
        (row, col), val = A.indices().numpy(), A.values().numpy()
        n = A.size(0)
        self.lu = scipy.sparse.linalg.splu(scipy.sparse.csc_matrix((val, (row, col)), shape=(n, n)))

    def step(self, p, V, w, p_bhp, dt):
        rhs = (V * p + dt * w * p_bhp).detach().cpu().double().numpy()
        return torch.from_numpy(self.lu.solve(rhs)).to(p)


def system_matrix(V, T_dt, edge_index, w, dt):
    """Sparse (coalesced) matrix diag(V) + L_T dt + dt diag(w) of the implicit step."""
    ei, t = to_undirected(edge_index, T_dt.view(-1, 1))
    n = V.numel()
    t = t.view(-1)
    offdiag = torch.sparse_coo_tensor(ei, -t, size=(n, n), device=t.device)
    diag = V.view(-1) - torch.sparse.sum(offdiag, dim=1).to_dense() + (dt * w).view(-1)
    idx = torch.arange(n, device=t.device)
    diag = torch.sparse_coo_tensor(torch.stack([idx, idx]), diag, size=(n, n), device=t.device)
    return (offdiag + diag).coalesce()


def roll_out(solver, n_steps, V, K, face_length, distance, edge_index, w, p_bhp, dt, keep, p0=None):
    """Pressure history of the cells `keep`, shape [len(keep), n_steps], starting from p0
    ([n, 1], default 0).

    The history buffer is float32 whatever the solver precision.
    """
    V = V.view(-1, 1)
    T_dt = transmissibility(K, face_length, distance, edge_index, dt)
    p = torch.zeros_like(w) if p0 is None else p0.to(w)
    if getattr(solver, "adjoint", False) and torch.is_grad_enabled():
        A = system_matrix(V, T_dt, edge_index, w, dt)
        return _AdjointRollOut.apply(A.values(), V, dt * w * p_bhp, p, A.indices(), n_steps,
                                     list(keep), solver.dtype)
    solver.factorise(V, T_dt, edge_index, w, dt)
    history = torch.zeros((len(keep), n_steps), device=w.device)
    for step in range(n_steps):
        p = solver.step(p, V, w, p_bhp, dt)
        history[:, step] = p[keep].squeeze()
    return history
