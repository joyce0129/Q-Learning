"""The state the Q-learner sees: one *situation* for each hidden cell.

A situation describes what the revealed numbers say about one hidden cell.
For every revealed number next to the cell it records two counts:

    mines still unaccounted for around that number, and
    hidden cells around that number that could hold them.

A mine is accounted for when the board proves it: a number with exactly as many
hidden neighbours as its value has a mine in every one of them (applied repeatedly).

The situation is the sorted list of those pairs, written as text, for example
    "1/3"        one neighbouring number: 1 mine left among 3 cells
    "0/2 1/3"    two numbers; the first has no mines left, so this cell is safe
    "none"       no revealed number touches this cell
    "mine"       the board proves this cell is a mine

The same situations occur on every board size, so a table of Q-values learned on
small boards can be read on 10x10 boards. Some situations that are common on 10x10
boards never occur on small ones.
"""
from __future__ import annotations

import numpy as np

from .env import neighbours


def proven_mines(flat: np.ndarray, nb) -> np.ndarray:
    hidden = flat < 0
    mine = np.zeros(len(flat), bool)
    changed = True
    while changed:
        changed = False
        for i in np.flatnonzero(flat > 0):
            hn = [x for x in nb[i] if hidden[x]]
            if len(hn) == flat[i] and not mine[hn].all():
                mine[hn] = True
                changed = True
    return mine


def situations(obs: np.ndarray):
    """Return (cells, names): the hidden cells (flat indices) and each one's situation."""
    h, w = obs.shape
    flat = obs.reshape(-1)
    nb = neighbours(h, w)
    hidden = flat < 0
    mine = proven_mines(flat, nb)
    cells = np.flatnonzero(hidden)
    pair_of = {}
    names = []
    for c in cells:
        if mine[c]:
            names.append("mine")
            continue
        pairs = []
        for x in nb[c]:
            if flat[x] > 0:
                if x not in pair_of:
                    left = int(flat[x] - mine[nb[x]].sum())
                    free = int((hidden[nb[x]] & ~mine[nb[x]]).sum())
                    pair_of[x] = (left, free)
                pairs.append(pair_of[x])
        names.append(" ".join(f"{a}/{b}" for a, b in sorted(pairs)) or "none")
    return cells, names
