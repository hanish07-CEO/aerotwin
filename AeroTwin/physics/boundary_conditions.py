"""Initial and boundary condition definitions and sampling for 2D turbine blade proxy."""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch

from utils.config import DomainConfig, PhysicsConfig


def analytic_initial_temperature_np(
    x: np.ndarray | float,
    y: np.ndarray | float,
    domain: DomainConfig,
    physics: PhysicsConfig,
) -> np.ndarray | float:
    """Smooth initial temperature profile T(x, y, t_min) across the blade cross-section.

    Models a hot-gas impingement thermal peak centered near the leading/mid-chord region
    superimposed over the ambient blade base temperature, vanishing smoothly at boundaries.
    """
    nx = (x - domain.x_min) / max(domain.x_max - domain.x_min, 1e-12)
    ny = (y - domain.y_min) / max(domain.y_max - domain.y_min, 1e-12)
    delta_t = physics.hot_peak_temp - physics.ambient_temp
    # Mode 1 + mild harmonic asymmetry representing leading-edge heating bias
    profile = np.sin(np.pi * nx) * np.sin(np.pi * ny) * (
        0.75 + 0.25 * np.sin(2.0 * np.pi * nx) * np.cos(np.pi * ny)
    )
    return physics.ambient_temp + delta_t * np.clip(profile, 0.0, None)


def analytic_initial_temperature_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    domain: DomainConfig,
    physics: PhysicsConfig,
) -> torch.Tensor:
    """PyTorch tensor implementation of the initial condition T(x, y, t_min)."""
    nx = (x - domain.x_min) / max(domain.x_max - domain.x_min, 1e-12)
    ny = (y - domain.y_min) / max(domain.y_max - domain.y_min, 1e-12)
    delta_t = physics.hot_peak_temp - physics.ambient_temp
    profile = torch.sin(torch.pi * nx) * torch.sin(torch.pi * ny) * (
        0.75 + 0.25 * torch.sin(2.0 * torch.pi * nx) * torch.cos(torch.pi * ny)
    )
    return physics.ambient_temp + delta_t * torch.clamp(profile, min=0.0)


def boundary_temperature_np(
    x: np.ndarray | float,
    y: np.ndarray | float,
    t: np.ndarray | float,
    domain: DomainConfig,
    physics: PhysicsConfig,
) -> np.ndarray | float:
    """Dirichlet boundary condition along cooled blade perimeter walls.

    Leading edge (x == x_min) experiences mild thermal film-cooling elevation that decays
    slightly over time, while remaining cooled walls stay near ambient/coolant temperature.
    """
    ny = (y - domain.y_min) / max(domain.y_max - domain.y_min, 1e-12)
    nt = (t - domain.t_min) / max(domain.t_max - domain.t_min, 1e-12)

    is_leading_edge = np.isclose(x, domain.x_min, atol=1e-7)
    leading_boost = 120.0 * np.sin(np.pi * ny) * np.exp(-0.5 * nt)
    return physics.ambient_temp + np.where(is_leading_edge, leading_boost, 0.0)


def boundary_temperature_torch(
    x: torch.Tensor,
    y: torch.Tensor,
    t: torch.Tensor,
    domain: DomainConfig,
    physics: PhysicsConfig,
) -> torch.Tensor:
    """PyTorch tensor implementation of the Dirichlet boundary temperature."""
    ny = (y - domain.y_min) / max(domain.y_max - domain.y_min, 1e-12)
    nt = (t - domain.t_min) / max(domain.t_max - domain.t_min, 1e-12)

    is_leading_edge = torch.isclose(
        x, torch.tensor(domain.x_min, dtype=x.dtype, device=x.device), atol=1e-6
    )
    leading_boost = 120.0 * torch.sin(torch.pi * ny) * torch.exp(-0.5 * nt)
    return physics.ambient_temp + torch.where(is_leading_edge, leading_boost, torch.zeros_like(x))


def sample_initial_condition_points(
    n_points: int,
    domain: DomainConfig,
    physics: PhysicsConfig,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (x, y, t_min, T_ic) tensors for initial condition enforcement."""
    rng = np.random.default_rng(seed + 202)
    x_np = rng.uniform(domain.x_min, domain.x_max, size=(n_points, 1))
    y_np = rng.uniform(domain.y_min, domain.y_max, size=(n_points, 1))
    t_np = np.full((n_points, 1), domain.t_min, dtype=np.float64)
    T_np = analytic_initial_temperature_np(x_np, y_np, domain, physics)

    return (
        torch.tensor(x_np, dtype=torch.float32, device=device),
        torch.tensor(y_np, dtype=torch.float32, device=device),
        torch.tensor(t_np, dtype=torch.float32, device=device),
        torch.tensor(T_np, dtype=torch.float32, device=device),
    )


def sample_boundary_condition_points(
    n_points: int,
    domain: DomainConfig,
    physics: PhysicsConfig,
    seed: int = 42,
    device: torch.device | str = "cpu",
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Sample (x, y, t, T_bc) tensors evenly across all 4 spatial boundary edges."""
    rng = np.random.default_rng(seed + 303)
    per_edge = max(1, n_points // 4)

    # Edge 1: x = x_min (leading edge)
    x1 = np.full((per_edge, 1), domain.x_min)
    y1 = rng.uniform(domain.y_min, domain.y_max, size=(per_edge, 1))
    t1 = rng.uniform(domain.t_min, domain.t_max, size=(per_edge, 1))

    # Edge 2: x = x_max (trailing edge)
    x2 = np.full((per_edge, 1), domain.x_max)
    y2 = rng.uniform(domain.y_min, domain.y_max, size=(per_edge, 1))
    t2 = rng.uniform(domain.t_min, domain.t_max, size=(per_edge, 1))

    # Edge 3: y = y_min (pressure side wall)
    x3 = rng.uniform(domain.x_min, domain.x_max, size=(per_edge, 1))
    y3 = np.full((per_edge, 1), domain.y_min)
    t3 = rng.uniform(domain.t_min, domain.t_max, size=(per_edge, 1))

    # Edge 4: y = y_max (suction side wall)
    rem = max(1, n_points - 3 * per_edge)
    x4 = rng.uniform(domain.x_min, domain.x_max, size=(rem, 1))
    y4 = np.full((rem, 1), domain.y_max)
    t4 = rng.uniform(domain.t_min, domain.t_max, size=(rem, 1))

    x_np = np.vstack([x1, x2, x3, x4])
    y_np = np.vstack([y1, y2, y3, y4])
    t_np = np.vstack([t1, t2, t3, t4])
    T_np = boundary_temperature_np(x_np, y_np, t_np, domain, physics)

    return (
        torch.tensor(x_np, dtype=torch.float32, device=device),
        torch.tensor(y_np, dtype=torch.float32, device=device),
        torch.tensor(t_np, dtype=torch.float32, device=device),
        torch.tensor(T_np, dtype=torch.float32, device=device),
    )
