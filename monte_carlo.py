"""
Monte Carlo Simulation

Provides three self-contained simulations plus a general-purpose runner:

1. estimate_pi        — estimate π by sampling random points in a unit square
2. simulate_portfolio — model portfolio value over time using geometric Brownian motion
3. bayesian_mc        — use Monte Carlo sampling to estimate a Bayesian posterior
4. run_simulation     — general-purpose runner for any user-supplied trial function
"""

import random
import math
import statistics
from collections.abc import Callable
from dataclasses import dataclass, field

from bayesian import bayesian_update


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SimulationResult:
    n_trials: int
    mean: float
    std_dev: float
    min_val: float
    max_val: float
    percentiles: dict[int, float] = field(default_factory=dict)

    def __str__(self) -> str:
        lines = [
            f"  Trials   : {self.n_trials:,}",
            f"  Mean     : {self.mean:.6f}",
            f"  Std Dev  : {self.std_dev:.6f}",
            f"  Min      : {self.min_val:.6f}",
            f"  Max      : {self.max_val:.6f}",
        ]
        if self.percentiles:
            pct_str = "  Pct      : " + "  ".join(
                f"p{k}={v:.6f}" for k, v in sorted(self.percentiles.items())
            )
            lines.append(pct_str)
        return "\n".join(lines)


def _summarise(samples: list[float], percentile_points: tuple[int, ...] = (5, 25, 50, 75, 95)) -> SimulationResult:
    pcts = {p: _percentile(samples, p) for p in percentile_points}
    return SimulationResult(
        n_trials=len(samples),
        mean=statistics.mean(samples),
        std_dev=statistics.stdev(samples) if len(samples) > 1 else 0.0,
        min_val=min(samples),
        max_val=max(samples),
        percentiles=pcts,
    )


def _percentile(data: list[float], p: int) -> float:
    sorted_data = sorted(data)
    idx = (p / 100) * (len(sorted_data) - 1)
    lo, hi = int(idx), min(int(idx) + 1, len(sorted_data) - 1)
    return sorted_data[lo] + (idx - lo) * (sorted_data[hi] - sorted_data[lo])


# ---------------------------------------------------------------------------
# 1. Estimate π
# ---------------------------------------------------------------------------

def estimate_pi(n_trials: int = 100_000, seed: int | None = None) -> SimulationResult:
    """
    Estimate π by the dartboard method.

    A random point (x, y) in the unit square [0,1]² is inside the quarter-circle
    of radius 1 iff x²+y² ≤ 1.  The ratio of inside points to total points
    converges to π/4, so π ≈ 4 * (inside / total).

    Each trial yields 1 (inside) or 0 (outside); the mean of those scaled by 4
    is the π estimate.  We accumulate running estimates every 1 000 trials so
    the result captures the convergence distribution.

    Args:
        n_trials: number of random darts to throw
        seed:     optional RNG seed for reproducibility

    Returns:
        SimulationResult where mean ≈ π
    """
    rng = random.Random(seed)
    inside = 0
    running_estimates: list[float] = []
    checkpoint = max(1, n_trials // 1000)

    for i in range(1, n_trials + 1):
        x, y = rng.random(), rng.random()
        if x * x + y * y <= 1.0:
            inside += 1
        if i % checkpoint == 0:
            running_estimates.append(4 * inside / i)

    return _summarise(running_estimates)


# ---------------------------------------------------------------------------
# 2. Portfolio simulation (geometric Brownian motion)
# ---------------------------------------------------------------------------

def simulate_portfolio(
    initial_value: float = 10_000.0,
    annual_return: float = 0.07,
    annual_volatility: float = 0.15,
    years: int = 10,
    n_trials: int = 10_000,
    seed: int | None = None,
) -> SimulationResult:
    """
    Simulate a portfolio's final value using Geometric Brownian Motion.

    Each trial evolves the portfolio through `years` annual steps:
        V_{t+1} = V_t * exp((μ - σ²/2) * dt + σ * √dt * Z)
    where Z ~ N(0,1) and dt = 1 year.

    Args:
        initial_value:    starting portfolio value
        annual_return:    expected annual return μ (e.g. 0.07 = 7%)
        annual_volatility: annual volatility σ (e.g. 0.15 = 15%)
        years:            investment horizon in years
        n_trials:         number of independent paths to simulate
        seed:             optional RNG seed

    Returns:
        SimulationResult of final portfolio values across all trials
    """
    rng = random.Random(seed)
    dt = 1.0
    drift = (annual_return - 0.5 * annual_volatility ** 2) * dt
    diffusion = annual_volatility * math.sqrt(dt)

    final_values: list[float] = []
    for _ in range(n_trials):
        value = initial_value
        for _ in range(years):
            z = rng.gauss(0, 1)
            value *= math.exp(drift + diffusion * z)
        final_values.append(value)

    return _summarise(final_values)


# ---------------------------------------------------------------------------
# 3. Bayesian posterior via Monte Carlo sampling
# ---------------------------------------------------------------------------

def bayesian_mc(
    prior: float,
    evidence: list[tuple[float, float]],
    n_trials: int = 50_000,
    noise: float = 0.01,
    seed: int | None = None,
) -> SimulationResult:
    """
    Estimate the Bayesian posterior using Monte Carlo sampling.

    Instead of computing the exact posterior analytically, this function
    samples slightly perturbed evidence to model real-world measurement
    uncertainty, then applies sequential Bayesian updates on each sample.
    The distribution of resulting posteriors shows how sensitive the
    posterior is to noise in the observed likelihoods.

    Args:
        prior:    P(H) — initial probability of the hypothesis
        evidence: list of (likelihood, likelihood_false) tuples
        n_trials: number of Monte Carlo samples
        noise:    standard deviation of Gaussian noise added to each likelihood
        seed:     optional RNG seed

    Returns:
        SimulationResult of posterior estimates across all trials
    """
    rng = random.Random(seed)

    def clamp(v: float) -> float:
        return max(1e-9, min(1.0 - 1e-9, v))

    posteriors: list[float] = []
    for _ in range(n_trials):
        p = prior
        for lh, lhf in evidence:
            noisy_lh  = clamp(lh  + rng.gauss(0, noise))
            noisy_lhf = clamp(lhf + rng.gauss(0, noise))
            p = bayesian_update(p, noisy_lh, noisy_lhf)
        posteriors.append(p)

    return _summarise(posteriors)


# ---------------------------------------------------------------------------
# 4. General-purpose Monte Carlo runner
# ---------------------------------------------------------------------------

def run_simulation(
    trial_fn: Callable[[random.Random], float],
    n_trials: int = 10_000,
    seed: int | None = None,
) -> SimulationResult:
    """
    General-purpose Monte Carlo runner.

    Calls `trial_fn(rng)` n_trials times and summarises the results.

    Args:
        trial_fn: callable that accepts a random.Random instance and returns
                  a float outcome for one trial
        n_trials: number of trials to run
        seed:     optional RNG seed

    Returns:
        SimulationResult summarising all trial outcomes

    Example:
        >>> import random
        >>> def roll_two_dice(rng):
        ...     return rng.randint(1, 6) + rng.randint(1, 6)
        >>> result = run_simulation(roll_two_dice, n_trials=100_000)
        >>> print(result)
    """
    rng = random.Random(seed)
    samples = [trial_fn(rng) for _ in range(n_trials)]
    return _summarise(samples)


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    print("=== 1. Estimate π ===")
    result = estimate_pi(n_trials=100_000, seed=42)
    print(result)
    print(f"  math.pi            : {math.pi:.6f}")

    print()
    print("=== 2. Portfolio Simulation (10-year, $10,000) ===")
    result = simulate_portfolio(
        initial_value=10_000,
        annual_return=0.07,
        annual_volatility=0.15,
        years=10,
        n_trials=10_000,
        seed=42,
    )
    print(result)

    print()
    print("=== 3. Bayesian MC (spam filter with noisy evidence) ===")
    evidence = [
        (0.8, 0.1),
        (0.7, 0.2),
        (0.9, 0.05),
    ]
    result = bayesian_mc(prior=0.20, evidence=evidence, n_trials=50_000, noise=0.02, seed=42)
    print(result)

    print()
    print("=== 4. General-purpose runner: sum of two dice ===")
    def roll_two_dice(rng: random.Random) -> float:
        return float(rng.randint(1, 6) + rng.randint(1, 6))

    result = run_simulation(roll_two_dice, n_trials=100_000, seed=42)
    print(result)
