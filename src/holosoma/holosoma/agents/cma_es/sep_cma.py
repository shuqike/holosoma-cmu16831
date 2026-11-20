"""sep-CMA-ES (Ros & Hansen 2008) and a running observation normaliser, in torch.

Diagonal-covariance CMA-ES, so it scales to thousands of parameters; maximises fitness. Runs on any torch device.
"""

from __future__ import annotations

import math

import torch


class SepCMA:
    """sep-CMA-ES with default (Hansen) settings and the sep-CMA learning-rate boost (n + 2) / 3."""

    def __init__(self, n: int, lam: int, sigma0: float, device: str | torch.device = "cpu"):
        self.n, self.lam, self.dev = n, lam, device
        self.mu = lam // 2
        w = math.log(self.mu + 0.5) - torch.log(torch.arange(1, self.mu + 1, device=device, dtype=torch.float64))
        self.w = (w / w.sum()).float()
        self.mueff = float(1.0 / (self.w.double() ** 2).sum())
        n_, me = float(n), self.mueff
        self.cs = (me + 2) / (n_ + me + 5)
        self.ds = 1 + 2 * max(0.0, math.sqrt((me - 1) / (n_ + 1)) - 1) + self.cs
        self.cc = (4 + me / n_) / (n_ + 4 + 2 * me / n_)
        c1 = 2 / ((n_ + 1.3) ** 2 + me)
        cmu = min(1 - c1, 2 * (me - 2 + 1 / me) / ((n_ + 2) ** 2 + me))
        self.c1 = min(1.0, c1 * (n_ + 2) / 3)
        self.cmu = min(1.0 - self.c1, cmu * (n_ + 2) / 3)
        self.chin = math.sqrt(n_) * (1 - 1 / (4 * n_) + 1 / (21 * n_ * n_))
        self.m = torch.zeros(n, device=device)
        self.D = torch.ones(n, device=device)  # diagonal of C
        self.ps = torch.zeros(n, device=device)
        self.pc = torch.zeros(n, device=device)
        self.sigma = sigma0
        self.gen = 0

    def ask(self) -> torch.Tensor:
        """Sample lam candidates, shape [lam, n]."""
        self.z = torch.randn(self.lam, self.n, device=self.dev)
        self.y = self.z * self.D.sqrt()
        return self.m + self.sigma * self.y

    def tell(self, fitness: torch.Tensor) -> None:
        """Update from the fitness of the last ask() (higher is better)."""
        order = torch.argsort(fitness, descending=True)[: self.mu]
        yw = (self.w[:, None] * self.y[order]).sum(0)
        zw = (self.w[:, None] * self.z[order]).sum(0)  # = C^-1/2 yw for diagonal C
        self.m = self.m + self.sigma * yw
        self.ps = (1 - self.cs) * self.ps + math.sqrt(self.cs * (2 - self.cs) * self.mueff) * zw
        hs = float(self.ps.norm() / math.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1)))) < (
            1.4 + 2 / (self.n + 1)
        ) * self.chin
        self.pc = (1 - self.cc) * self.pc + hs * math.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        self.D = (
            (1 - self.c1 - self.cmu) * self.D
            + self.c1 * (self.pc**2 + (1 - hs) * self.cc * (2 - self.cc) * self.D)
            + self.cmu * (self.w[:, None] * self.y[order] ** 2).sum(0)
        )
        self.sigma *= math.exp((self.cs / self.ds) * (float(self.ps.norm()) / self.chin - 1))
        self.gen += 1


class RunningNorm:
    """Running mean / std of observations (batched Welford). std is floored at `floor`."""

    def __init__(self, d: int, device: str | torch.device = "cpu", floor: float = 0.1):
        # floor 0.1: Holosoma's observations are already scaled to O(1); near-constant inputs would otherwise be
        # amplified up to 1 / floor
        self.n = 0.0
        self.floor = floor
        self.mean = torch.zeros(d, device=device)
        self.m2 = torch.zeros(d, device=device)

    def update(self, x: torch.Tensor) -> None:
        b = x.shape[0]
        if b == 0:
            return
        bm = x.mean(0)
        bv = x.var(0, unbiased=False)
        tot = self.n + b
        delta = bm - self.mean
        self.mean = self.mean + delta * b / tot
        self.m2 = self.m2 + bv * b + delta**2 * self.n * b / tot
        self.n = tot

    def std(self) -> torch.Tensor:
        return (self.m2 / max(self.n, 1.0)).sqrt().clamp(min=self.floor)
