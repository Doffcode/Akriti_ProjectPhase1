"""Nonlinear PCA (NLPCA) 5-layer bottleneck autoencoder per Reddy et al. (2019)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


class _NLPCANet(nn.Module):
    """5-layer autoencoder: input -> enc_hidden -> bottleneck -> dec_hidden -> output."""

    def __init__(self, input_dim: int, bottleneck_dim: int) -> None:
        super().__init__()
        hidden_dim = max(bottleneck_dim * 2, min(512, (input_dim + bottleneck_dim) // 2))
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.Tanh(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(bottleneck_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, input_dim),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        recon = self.decoder(z)
        return z, recon


class NLPCAReducer:
    """Scikit-learn compatible wrapper around the 5-layer NLPCA autoencoder."""

    def __init__(self, compression_ratio: int = 20, min_components: int = 12, epochs: int = 80, lr: float = 1e-3, device: str = "cpu") -> None:
        self.compression_ratio = max(2, compression_ratio)
        self.min_components = min_components
        self.epochs = epochs
        self.lr = lr
        self.device = device
        self.net: _NLPCANet | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.input_dim_: int = 0
        self.bottleneck_dim_: int = 0

    def fit(self, X: np.ndarray) -> NLPCAReducer:
        X = np.asarray(X, dtype=np.float32)
        self.input_dim_ = X.shape[1]
        self.bottleneck_dim_ = max(self.min_components, self.input_dim_ // self.compression_ratio)
        self.bottleneck_dim_ = min(self.bottleneck_dim_, self.input_dim_)

        self.mean_ = X.mean(axis=0, keepdims=True)
        self.std_ = np.maximum(X.std(axis=0, keepdims=True), 1e-6)
        X_norm = (X - self.mean_) / self.std_

        self.net = _NLPCANet(self.input_dim_, self.bottleneck_dim_).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.lr, weight_decay=1e-5)
        loss_fn = nn.MSELoss()

        tensor_x = torch.from_numpy(X_norm).to(self.device)
        batch_size = min(64, len(X_norm))
        self.net.train()
        for _ in range(self.epochs):
            perm = torch.randperm(len(tensor_x), device=self.device)
            for start in range(0, len(tensor_x), batch_size):
                batch = tensor_x[perm[start : start + batch_size]]
                _, recon = self.net(batch)
                loss = loss_fn(recon, batch)
                opt.zero_grad()
                loss.backward()
                opt.step()
        self.net.eval()
        return self

    def to(self, device: str) -> NLPCAReducer:
        self.device = device
        if self.net is not None:
            self.net = self.net.to(device)
        return self

    @torch.no_grad()
    def transform(self, X: np.ndarray) -> np.ndarray:
        if self.net is None or self.mean_ is None or self.std_ is None:
            raise RuntimeError("NLPCAReducer must be fitted before transform().")
        X_norm = (np.asarray(X, dtype=np.float32) - self.mean_) / self.std_
        t = torch.from_numpy(X_norm).to(self.device)
        self.net.eval()
        return self.net.encode(t).cpu().numpy()

    def fit_transform(self, X: np.ndarray) -> np.ndarray:
        return self.fit(X).transform(X)
