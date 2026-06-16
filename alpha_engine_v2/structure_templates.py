
import numpy as np


def and_op(a, b):
    return a * b


def add_op(a, b):
    return a + b


def sub_op(a, b):
    return a - b


def cond_op(cond, a, b):
    return np.where(cond > 0, a, b)


def filter_op(signal, filt):
    return signal * (filt > 0)


TEMPLATES = [
    ("add", add_op),
    ("sub", sub_op),
    ("and", and_op),
    ("cond", cond_op),
    ("filter", filter_op),
]
