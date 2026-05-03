"""Interpretable Neural Network for panel data (Yang, Zheng & E, 2020).

The architecture follows Section 2.2:

    g(x; theta) = g^(4) o g^(3) o g^(2) o g^(1) (x)

  * g^(1) : decision-tree-like splitting   sigmoid(c x + d)        (per feature)
  * g^(2) : dimension reduction Re(x)      sparse linear combination
  * g^(3) : persistent change filter D     (PersistentChangeFilter)
  * g^(4) : final logistic / linear layer  with L1 (or group-Lasso) penalty

Inputs are stacked features x_{ijt}, t = t, t-1, ..., t-s+1 (panel data).
The lasso penalty on g^(4) implements *effective variable selection*.
"""
from __future__ import annotations
from typing import Sequence, Optional, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from .filters import PersistentChangeFilter


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
class _Splitting(nn.Module):
    """g^(1) — decision-tree-like splitting Sp(x) = sigmoid(c * x + d)."""
    def __init__(self, n_features: int):
        super().__init__()
        self.c = nn.Parameter(torch.ones(n_features))
        self.d = nn.Parameter(torch.zeros(n_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.c * x + self.d)


class _DimReduction(nn.Module):
    """g^(2) — sparse linear combination ``Re(x) = W x`` with W : m -> n (n < m)."""
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.W = nn.Parameter(torch.randn(out_dim, in_dim) * 0.05)
        self.b = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x @ self.W.t() + self.b)


# ---------------------------------------------------------------------------
# Network
# ---------------------------------------------------------------------------
class _INNNet(nn.Module):
    def __init__(self, n_features: int, n_lags: int, reduced_dim: int = 8,
                 task: str = "binary"):
        super().__init__()
        self.n_features = n_features
        self.n_lags     = n_lags
        self.reduced    = reduced_dim
        self.task       = task

        self.split = _Splitting(n_features)                   # g^(1) per feature
        self.reduce = _DimReduction(n_features, reduced_dim)  # g^(2)
        self.pcf    = nn.ModuleList([PersistentChangeFilter()
                                     for _ in range(reduced_dim)])  # g^(3)
        self.head   = nn.Linear(reduced_dim, 1)               # g^(4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x : (B, T, m) raw input."""
        B, T, m = x.shape
        # g^(1) per feature, per time step --------------------------------------
        h1 = self.split(x.reshape(-1, m)).reshape(B, T, m)
        # g^(2) — sparse dim reduction ----------------------------------------
        h2 = self.reduce(h1.reshape(-1, m)).reshape(B, T, self.reduced)
        # g^(3) — persistent change filter applied along time per reduced dim --
        feats = []
        for j, pcf in enumerate(self.pcf):
            feats.append(pcf(h2[:, :, j]))                    # (B,)
        f  = torch.stack(feats, dim=1)                        # (B, R)
        # g^(4) — head with L1 penalty handled outside --------------------------
        z  = self.head(f).squeeze(-1)
        if self.task == "binary":
            return torch.sigmoid(z), f
        return z, f


# ---------------------------------------------------------------------------
# High-level estimator
# ---------------------------------------------------------------------------
class INNPanel:
    """Interpretable Neural Network for panel data.

    Parameters
    ----------
    lags : int
        Number of lagged periods to stack in the input (s in the paper).
    reduced_dim : int
        Dimension after g^(2) — the bottleneck whose activations are
        the *interpretable features*.
    task : 'binary' or 'regression'
    lambda_l1 : float
        L1 penalty on the final head (effective variable selection).
    epochs, lr, batch_size, device : usual training options.
    """
    name  = "Interpretable NN (Yang–Zheng–E)"
    is_nn = True

    def __init__(self, lags: int = 6, reduced_dim: int = 8, task: str = "binary",
                 lambda_l1: float = 1e-3, epochs: int = 200, lr: float = 1e-2,
                 batch_size: int = 256, device: str = "cpu", verbose: bool = False):
        self.lags = lags
        self.reduced_dim = reduced_dim
        self.task = task
        self.lambda_l1 = lambda_l1
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.device = device
        self.verbose = verbose
        self.history_: List[float] = []

    # ----- panel -> stacked tensor ------------------------------------------
    def _stack(self, df: pd.DataFrame, y: str, X: Sequence[str],
               unit: str, time: str):
        df = df.sort_values([unit, time]).copy()
        units, periods = sorted(df[unit].unique()), sorted(df[time].unique())
        T, m = len(periods), len(X)
        Xs, Ys, idx = [], [], []
        for u, g in df.groupby(unit, sort=True):
            g = g.sort_values(time)
            Xa = g[list(X)].to_numpy(float)
            ya = g[y].to_numpy(float)
            for t0 in range(self.lags - 1, len(g)):
                Xs.append(Xa[t0 - self.lags + 1: t0 + 1])
                Ys.append(ya[t0])
                idx.append((u, g[time].iloc[t0]))
        Xs = np.stack(Xs, axis=0)
        Ys = np.array(Ys, dtype=float)
        # min-max scale per feature into [0,1] (per the paper) ----------------
        mn = Xs.reshape(-1, m).min(axis=0)
        mx = Xs.reshape(-1, m).max(axis=0)
        rng = np.where(mx - mn > 0, mx - mn, 1.0)
        Xs = (Xs - mn) / rng
        self._scale_min = mn
        self._scale_rng = rng
        return Xs, Ys, idx

    # ----- training ---------------------------------------------------------
    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        Xs, Ys, idx = self._stack(df, y, X, unit, time)
        self._train_idx = idx
        self.net_ = _INNNet(n_features=len(X), n_lags=self.lags,
                            reduced_dim=self.reduced_dim, task=self.task).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = (nn.BCELoss() if self.task == "binary" else nn.MSELoss())
        x_t = torch.tensor(Xs, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(Ys, dtype=torch.float32, device=self.device)
        n = len(Ys)
        self.history_ = []
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss = 0.0
            for s in range(0, n, self.batch_size):
                b = perm[s: s + self.batch_size]
                xb, yb = x_t[b], y_t[b]
                opt.zero_grad()
                yhat, _ = self.net_(xb)
                loss = loss_fn(yhat, yb)
                # L1 penalty on the head (effective variable selection) ------
                l1 = self.net_.head.weight.abs().sum()
                loss_total = loss + self.lambda_l1 * l1
                loss_total.backward()
                opt.step()
                ep_loss += loss.item() * len(b)
            ep_loss /= n
            self.history_.append(ep_loss)
            if self.verbose and (ep % max(self.epochs // 10, 1) == 0):
                print(f"epoch {ep:4d}  loss={ep_loss:.4f}")
        # store fitted -----------------------------------------------------------
        self.net_.eval()
        with torch.no_grad():
            yhat, feats = self.net_(x_t)
        self.fitted_ = yhat.cpu().numpy()
        self.features_ = feats.cpu().numpy()           # (N*, R)
        self.resid_ = Ys - self.fitted_
        self.params_  = pd.Series(self.net_.head.weight.detach().cpu().numpy().ravel(),
                                  index=[f"feat_{j}" for j in range(self.reduced_dim)])
        # k of each persistent-change filter ---------------------------------
        self.k_filter_ = pd.Series(
            [pcf.k.item() for pcf in self.net_.pcf],
            index=[f"feat_{j}" for j in range(self.reduced_dim)],
            name="k")
        self.n_obs_ = len(Ys)
        self.k_     = sum(p.numel() for p in self.net_.parameters())
        self.X_train_ = Xs
        self.y_train_ = Ys
        return self

    # ----- predict -----------------------------------------------------------
    def predict(self, df):
        Xs, _, _ = self._stack(df, self.y_name_, self.X_names_,
                               self.unit_, self.time_)
        x_t = torch.tensor(Xs, dtype=torch.float32, device=self.device)
        self.net_.eval()
        with torch.no_grad():
            yhat, _ = self.net_(x_t)
        return yhat.cpu().numpy()

    # ----- introspection -----------------------------------------------------
    def feature_importance(self) -> pd.Series:
        """Absolute value of head weights — the effective variable selector."""
        w = self.net_.head.weight.detach().cpu().numpy().ravel()
        s = pd.Series(np.abs(w), index=[f"feat_{j}" for j in range(self.reduced_dim)])
        return s.sort_values(ascending=False)

    def summary(self) -> str:
        from tabulate import tabulate
        rows = list(zip(self.params_.index, self.params_.values, self.k_filter_.values))
        return ("\n".join([
            self.name,
            f"  N = {self.n_obs_}, params = {self.k_}",
            f"  task = {self.task}, lags = {self.lags}, reduced_dim = {self.reduced_dim}",
            tabulate(rows, headers=["feature", "head weight", "k (PCF)"],
                     tablefmt="github"),
        ]))
