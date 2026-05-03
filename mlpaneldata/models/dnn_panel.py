"""Deep Neural Network panel estimator with common + idiosyncratic
decomposition (Chronopoulos et al., 2023).

Following Section 2 of the paper, we model

    y_it = h(x_it; theta) + h_i(x_it; theta_i) + eps_it,

where ``h(.)`` is a *common* network shared across units and ``h_i(.)`` is
an *idiosyncratic* network whose parameters vary by unit (in practice we
implement this as a small per-unit head on top of a shared trunk so the
number of parameters stays manageable).

The estimator supports:

* Demeaning (``E(y_i) = 0`` per Section 2) — handled by subtracting unit
  means before fitting.
* Lasso / ridge regularization on the idiosyncratic head, so that
  ``theta_i -> 0`` collapses the model to a pure pooled DNN.
* Reproducible partial-derivative analysis (see ``diagnostics.py``).
"""
from __future__ import annotations
from typing import Sequence, Optional, List
import numpy as np
import pandas as pd
import torch
import torch.nn as nn


def _mlp(in_dim: int, hidden: Sequence[int], out_dim: int = 1,
         activation: nn.Module = nn.ReLU) -> nn.Sequential:
    layers, d = [], in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), activation()]
        d = h
    layers += [nn.Linear(d, out_dim)]
    return nn.Sequential(*layers)


class _DNNPanelNet(nn.Module):
    def __init__(self, in_dim: int, n_units: int, hidden: Sequence[int],
                 idiosyncratic: bool = True):
        super().__init__()
        self.common = _mlp(in_dim, hidden, 1)
        self.idiosyncratic = idiosyncratic
        if idiosyncratic:
            # per-unit linear head on top of the common trunk's last hidden ----
            self.trunk_dim = hidden[-1]
            # build a separate trunk that returns features (for the
            # idiosyncratic head)
            self.trunk = _mlp(in_dim, hidden[:-1], hidden[-1])
            self.head_i = nn.Embedding(n_units, hidden[-1] + 1)  # +1 for bias

    def forward(self, x: torch.Tensor, unit_ids: torch.Tensor) -> torch.Tensor:
        h = self.common(x).squeeze(-1)
        if self.idiosyncratic:
            f = torch.relu(self.trunk(x))                     # (B, H)
            w = self.head_i(unit_ids)                         # (B, H+1)
            wb, b = w[:, :-1], w[:, -1]
            h = h + (f * wb).sum(dim=1) + b
        return h


class DNNPanel:
    """Deep Neural Network panel estimator (common + idiosyncratic)."""
    name = "Deep NN Panel (Chronopoulos et al.)"
    is_nn = True

    def __init__(self, hidden: Sequence[int] = (32, 32),
                 idiosyncratic: bool = True,
                 lambda_idio: float = 1e-3,
                 epochs: int = 300, lr: float = 1e-3, batch_size: int = 256,
                 demean_y: bool = True, device: str = "cpu",
                 verbose: bool = False):
        self.hidden = list(hidden)
        self.idiosyncratic = idiosyncratic
        self.lambda_idio = lambda_idio
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.demean_y = demean_y
        self.device = device
        self.verbose = verbose
        self.history_: List[float] = []

    def fit(self, df, y, X, unit="unit", time="time"):
        self.df_, self.y_name_, self.X_names_ = df.copy(), y, list(X)
        self.unit_, self.time_ = unit, time
        df = df.sort_values([unit, time])
        Y  = df[y].to_numpy(float)
        Xa = df[list(X)].to_numpy(float)
        u  = df[unit].to_numpy()

        # standardise inputs ---------------------------------------------------
        self._mu_x = Xa.mean(axis=0)
        self._sd_x = Xa.std(axis=0) + 1e-8
        Xn = (Xa - self._mu_x) / self._sd_x
        # demean y per-unit (E(y_i) = 0 in the paper) -------------------------
        if self.demean_y:
            self._unit_mu = pd.Series(Y).groupby(u).transform("mean").to_numpy()
            Yc = Y - self._unit_mu
        else:
            self._unit_mu = np.zeros_like(Y)
            Yc = Y

        # encode units --------------------------------------------------------
        self.units_ = np.unique(u)
        u_id = pd.Series(u).map({uu: i for i, uu in enumerate(self.units_)}).to_numpy()
        self.net_ = _DNNPanelNet(in_dim=len(X), n_units=len(self.units_),
                                 hidden=self.hidden,
                                 idiosyncratic=self.idiosyncratic).to(self.device)
        opt = torch.optim.Adam(self.net_.parameters(), lr=self.lr)
        loss_fn = nn.MSELoss()
        x_t = torch.tensor(Xn, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(Yc, dtype=torch.float32, device=self.device)
        u_t = torch.tensor(u_id, dtype=torch.long, device=self.device)
        n = len(Yc)
        self.history_ = []
        for ep in range(self.epochs):
            perm = torch.randperm(n, device=self.device)
            ep_loss = 0.0
            for s in range(0, n, self.batch_size):
                b = perm[s: s + self.batch_size]
                opt.zero_grad()
                yhat = self.net_(x_t[b], u_t[b])
                loss = loss_fn(yhat, y_t[b])
                if self.idiosyncratic:
                    l2_i = (self.net_.head_i.weight ** 2).mean()
                    loss = loss + self.lambda_idio * l2_i
                loss.backward()
                opt.step()
                ep_loss += loss.item() * len(b)
            ep_loss /= n
            self.history_.append(ep_loss)
            if self.verbose and (ep % max(self.epochs // 10, 1) == 0):
                print(f"epoch {ep:4d}  loss={ep_loss:.4f}")

        # fitted ----------------------------------------------------------------
        self.net_.eval()
        with torch.no_grad():
            yhat = self.net_(x_t, u_t).cpu().numpy()
        self.fitted_ = yhat + self._unit_mu
        self.resid_  = Y - self.fitted_
        self.n_obs_  = len(Y)
        self.k_      = sum(p.numel() for p in self.net_.parameters())
        # placeholder coefficients for table API ------------------------------
        self.params_  = pd.Series([np.nan], index=["(NN)"])
        return self

    def predict(self, df):
        df = df.sort_values([self.unit_, self.time_])
        Xa = df[self.X_names_].to_numpy(float)
        Xn = (Xa - self._mu_x) / self._sd_x
        u  = df[self.unit_].to_numpy()
        u_id = pd.Series(u).map({uu: i for i, uu in enumerate(self.units_)}).fillna(0).to_numpy().astype(int)
        x_t = torch.tensor(Xn, dtype=torch.float32, device=self.device)
        u_t = torch.tensor(u_id, dtype=torch.long, device=self.device)
        self.net_.eval()
        with torch.no_grad():
            yhat = self.net_(x_t, u_t).cpu().numpy()
        # add unit mean back
        if self.demean_y:
            mu = pd.Series(self.df_[self.y_name_].to_numpy()).groupby(
                self.df_[self.unit_].to_numpy()).mean()
            mu_v = pd.Series(u).map(mu).fillna(mu.mean()).to_numpy()
            yhat = yhat + mu_v
        return yhat

    def summary(self) -> str:
        return ("\n".join([
            self.name,
            f"  N = {self.n_obs_}, params = {self.k_}",
            f"  hidden = {self.hidden}, idiosyncratic = {self.idiosyncratic}",
            f"  lambda_idio = {self.lambda_idio}, epochs = {self.epochs}",
        ]))
