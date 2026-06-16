
import numpy as np
import pandas as pd


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def soft_cross(x):
    return sigmoid(x / (x.std() + 1e-6))


def soft_extreme(x):
    rank = x.groupby(level=0).rank(pct=True)
    return (rank - 0.5) * 2


def event_decay(event, halflife=3):
    return event.groupby(level=1).apply(
        lambda x: x.ewm(halflife=halflife).mean()
    ).droplevel(0)
