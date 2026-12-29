"""Group normalization used by the visual GRPO experiment."""
import math


def compute_veto_gated_advantages(rewards: list[float], vetos: list[bool]) -> tuple[list[float], bool, float]:
    """Veto-gated GRPO advantages: never assign positive advantage to a vetoed rollout; zero out all-veto/flat groups."""
    n = len(rewards)
    if n < 2 or all(vetos):
        return [0.0] * n, False, 0.0
    mu = sum(rewards) / float(n)
    var = sum((r - mu) ** 2 for r in rewards) / float(n)
    std = math.sqrt(var)
    if std < 1e-4:
        return [0.0] * n, False, std
    advs = [(r - mu) / (std + 1e-3) for r in rewards]
    # Hard anti-boost guard: a vetoed rollout may NEVER receive a positive advantage
    advs = [min(0.0, a) if v else a for a, v in zip(advs, vetos)]
    return advs, True, std
