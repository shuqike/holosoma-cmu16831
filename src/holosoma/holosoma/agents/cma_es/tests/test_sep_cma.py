"""Toy-problem checks of sep-CMA-ES and the running observation normaliser (CPU, a few seconds)."""

import torch

from holosoma.agents.cma_es.sep_cma import RunningNorm, SepCMA


def _optimise(es, f, gens):
    for _ in range(gens):
        x = es.ask()
        es.tell(f(x))
    return es


def test_sphere_converges():
    torch.manual_seed(0)
    n = 30
    target = torch.linspace(-1, 1, n)
    es = _optimise(SepCMA(n, 16, 0.5), lambda x: -((x - target) ** 2).sum(1), 300)
    assert float((es.m - target).norm()) < 1e-3


def test_sphere_high_dim_improves():
    torch.manual_seed(0)
    n = 2929  # size of the linear policy
    target = torch.linspace(-1, 1, n)
    start = float(target.norm())
    es = _optimise(SepCMA(n, 256, 0.5), lambda x: -((x - target) ** 2).sum(1), 150)
    assert float((es.m - target).norm()) < 0.5 * start


def test_ill_conditioned_ellipsoid():
    # separable ellipsoid with condition number 1e6: the diagonal covariance must learn the scaling
    torch.manual_seed(0)
    n = 20
    scale = 10 ** (3 * torch.arange(n) / (n - 1))
    es = _optimise(SepCMA(n, 16, 0.5), lambda x: -((scale * (x - 1)) ** 2).sum(1), 1500)
    assert float((es.m - 1).norm()) < 1e-2


def test_ask_shape_and_generation_count():
    es = SepCMA(7, 10, 0.3)
    x = es.ask()
    assert x.shape == (10, 7)
    es.tell(torch.zeros(10))
    assert es.gen == 1


def test_running_norm_matches_batch_statistics():
    torch.manual_seed(0)
    norm = RunningNorm(3, floor=1e-3)
    data = torch.randn(1000, 3) * torch.tensor([1.0, 2.0, 0.5]) + torch.tensor([0.0, 3.0, -1.0])
    for chunk in data.split(137):
        norm.update(chunk)
    assert torch.allclose(norm.mean, data.mean(0), atol=1e-4)
    assert torch.allclose(norm.std(), data.std(0, unbiased=False), atol=1e-2)


def test_running_norm_floor_and_empty_batch():
    norm = RunningNorm(2, floor=0.1)
    norm.update(torch.empty(0, 2))
    assert norm.n == 0
    norm.update(torch.ones(5, 2))
    assert torch.all(norm.std() >= 0.1)
