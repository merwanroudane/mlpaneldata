"""Persistent Change Filter (Yang, Zheng & E, 2020).

The persistent change filter D({x_tau}) = p_T - q_T is built recursively:

    p_1     = x_1
    p_{t+1} = [1 + k * (x_{t+1} - 1)] * p_t + x_{t+1}
    q_1     = 1 - x_1
    q_{t+1} = [1 + k * (-x_{t+1})] * q_t + (1 - x_{t+1})

with k in [0, 1] a smoothing parameter that the network learns.  The filter
captures the *duration* of a persistent jump (or drop) in a sequence
x_t in [0, 1] and is differentiable everywhere — so it can be plugged into a
backprop pipeline.  Equation references are to Section 2.3 of the paper.
"""
from __future__ import annotations
import torch
import torch.nn as nn


class PersistentChangeFilter(nn.Module):
    """Differentiable persistent change filter for a univariate sequence.

    Parameters
    ----------
    init_k : float, default 0.5
        Initial value of the trainable smoothing parameter k.
    bound  : str, default 'sigmoid'
        Strategy to keep k in [0, 1] — 'sigmoid' uses a logistic re-param,
        'clip' simply hard-clips after every step.
    """

    def __init__(self, init_k: float = 0.5, bound: str = "sigmoid"):
        super().__init__()
        if bound not in {"sigmoid", "clip"}:
            raise ValueError("bound must be 'sigmoid' or 'clip'")
        self.bound = bound
        if bound == "sigmoid":
            init_logit = torch.logit(torch.tensor(float(init_k)).clamp(1e-3, 1 - 1e-3))
            self._k_raw = nn.Parameter(init_logit)
        else:
            self._k_raw = nn.Parameter(torch.tensor(float(init_k)))

    @property
    def k(self) -> torch.Tensor:
        if self.bound == "sigmoid":
            return torch.sigmoid(self._k_raw)
        return self._k_raw.clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the filter along the time dimension.

        x : (B, T) or (B, T, F) — values in [0, 1].
        Returns the filter value at the terminal period:
            (B,) or (B, F).
        """
        squeeze_back = False
        if x.dim() == 2:
            x = x.unsqueeze(-1)
            squeeze_back = True
        B, T, F = x.shape
        k = self.k
        p = x[:, 0, :]
        q = 1.0 - x[:, 0, :]
        for t in range(1, T):
            xt = x[:, t, :]
            p = (1.0 + k * (xt - 1.0)) * p + xt
            q = (1.0 + k * (-xt))      * q + (1.0 - xt)
        out = p - q
        return out.squeeze(-1) if squeeze_back else out

    def trace(self, x: torch.Tensor) -> torch.Tensor:
        """Return the full trace p_t - q_t for plotting."""
        squeeze_back = False
        if x.dim() == 2:
            x = x.unsqueeze(-1)
            squeeze_back = True
        B, T, F = x.shape
        k = self.k
        p = x[:, 0, :]
        q = 1.0 - x[:, 0, :]
        out = [p - q]
        for t in range(1, T):
            xt = x[:, t, :]
            p = (1.0 + k * (xt - 1.0)) * p + xt
            q = (1.0 + k * (-xt))      * q + (1.0 - xt)
            out.append(p - q)
        out = torch.stack(out, dim=1)            # (B, T, F)
        return out.squeeze(-1) if squeeze_back else out
