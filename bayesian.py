"""
Bayesian Probability Update Function

Bayes' Theorem:
    P(H|E) = P(E|H) * P(H) / P(E)

Where:
    P(H)    = prior probability (existing belief before new data)
    P(E|H)  = likelihood (probability of observing evidence given hypothesis is true)
    P(E|¬H) = likelihood of evidence given hypothesis is false
    P(H|E)  = posterior probability (updated belief after incorporating new evidence)
    P(E)    = marginal probability of evidence = P(E|H)*P(H) + P(E|¬H)*P(¬H)
"""


def bayesian_update(prior: float, likelihood: float, likelihood_false: float) -> float:
    """
    Update a probability estimate using Bayes' Theorem.

    Args:
        prior:            P(H)    - existing probability of the hypothesis (0.0 to 1.0)
        likelihood:       P(E|H)  - probability of observing the new evidence
                                    if the hypothesis is true (0.0 to 1.0)
        likelihood_false: P(E|¬H) - probability of observing the new evidence
                                    if the hypothesis is false (0.0 to 1.0)

    Returns:
        posterior: P(H|E) - updated probability after incorporating the new evidence

    Raises:
        ValueError: if any argument is outside [0.0, 1.0], or if the marginal
                    probability P(E) is zero (impossible evidence configuration)
    """
    for name, value in [("prior", prior), ("likelihood", likelihood),
                        ("likelihood_false", likelihood_false)]:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"{name} must be between 0.0 and 1.0, got {value}")

    # P(E) = P(E|H)*P(H) + P(E|¬H)*P(¬H)
    marginal = likelihood * prior + likelihood_false * (1.0 - prior)

    if marginal == 0.0:
        raise ValueError(
            "Marginal probability P(E) is zero — the observed evidence is "
            "impossible under both the hypothesis and its complement."
        )

    # P(H|E) = P(E|H) * P(H) / P(E)
    posterior = (likelihood * prior) / marginal
    return posterior


def bayesian_update_series(prior: float, evidence: list[tuple[float, float]]) -> float:
    """
    Sequentially apply multiple pieces of evidence to a prior probability.

    Each piece of evidence is applied one at a time; the posterior from each
    step becomes the prior for the next (the standard sequential Bayes update).

    Args:
        prior:    P(H) - initial probability of the hypothesis (0.0 to 1.0)
        evidence: list of (likelihood, likelihood_false) tuples, one per
                  observation, where each tuple is (P(E_i|H), P(E_i|¬H))

    Returns:
        Final posterior probability after all evidence has been incorporated.
    """
    probability = prior
    for i, (lh, lh_false) in enumerate(evidence):
        probability = bayesian_update(probability, lh, lh_false)
    return probability


# ---------------------------------------------------------------------------
# Example usage
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Single Bayesian Update ===")
    # Medical test example:
    #   Prior:            1% of the population has a disease  → P(H) = 0.01
    #   Sensitivity:      test is positive 95% of the time when disease present → P(E|H)  = 0.95
    #   False-positive:   test is positive 5% of the time when disease absent   → P(E|¬H) = 0.05
    prior = 0.01
    likelihood = 0.95
    likelihood_false = 0.05

    posterior = bayesian_update(prior, likelihood, likelihood_false)
    print(f"  Prior P(H)         = {prior:.4f}")
    print(f"  Likelihood P(E|H)  = {likelihood:.4f}")
    print(f"  Likelihood P(E|¬H) = {likelihood_false:.4f}")
    print(f"  Posterior P(H|E)   = {posterior:.4f}")

    print()
    print("=== Sequential Bayesian Updates ===")
    # Spam filter example:
    #   Prior: 20% of emails are spam → P(H) = 0.20
    #   Three words observed, each with its own likelihood ratios
    evidence = [
        (0.8, 0.1),   # word "FREE":    P(E1|spam)=0.80, P(E1|not spam)=0.10
        (0.7, 0.2),   # word "WINNER":  P(E2|spam)=0.70, P(E2|not spam)=0.20
        (0.9, 0.05),  # word "PRIZE":   P(E3|spam)=0.90, P(E3|not spam)=0.05
    ]
    prior = 0.20
    final = bayesian_update_series(prior, evidence)
    print(f"  Initial prior = {prior:.4f}")
    for i, (lh, lhf) in enumerate(evidence, 1):
        print(f"  Evidence {i}: P(E|H)={lh}, P(E|¬H)={lhf}")
    print(f"  Final posterior   = {final:.4f}")
