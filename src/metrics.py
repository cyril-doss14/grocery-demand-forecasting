import numpy as np


def rmsle(y, p) -> float:
    return float(np.sqrt(np.mean((np.log1p(np.clip(p, 0, None)) - np.log1p(y)) ** 2)))


def wape(y, p) -> float:
    return float(np.abs(np.asarray(y) - np.asarray(p)).sum() / max(np.abs(y).sum(), 1e-9))


def order_cost(y, p, under_cost=1.0, over_cost=0.4) -> dict:
    """Stock ordered = forecast. Each unit short loses its margin (`under_cost`);
    each unit left over costs waste and holding (`over_cost`)."""
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 0, None)
    short = np.clip(y - p, 0, None)
    over = np.clip(p - y, 0, None)
    return {"units_short": float(short.sum()), "units_over": float(over.sum()),
            "cost": float(short.sum() * under_cost + over.sum() * over_cost),
            "fill_rate": float(1 - short.sum() / max(y.sum(), 1e-9))}
