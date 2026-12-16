"""Tests of choose_action and update (Part 1). The grader runs the same tests."""
from __future__ import annotations

import numpy as np


def _close(a, b):
    return abs(float(a) - float(b)) < 1e-9


def test_update(update) -> list[str]:
    cases = [  # (old, reward, next_best, n, alpha) -> expected
        ((0.5, 1.0, None, 1, "1/n"), 1.0),
        ((2.0, -1.0, None, 4, "1/n"), 1.25),
        ((1.0, 1.0, 3.0, 5, 0.5), 2.5),
        ((0.0, 2.0, 0.0, 1, 0.1), 0.2),
        ((4.0, 1.0, 2.0, 10, 1.0), 3.0),
        ((1.0, 3.0, 1.5, 3, "1/n"), 13 / 6),
    ]
    probs = []
    unset = object()
    for args, want in cases:
        got = unset
        try:
            got = update(*args)
            ok = _close(got, want)
        except NotImplementedError:
            return ["update is not written yet"]
        except Exception as e:  # noqa: BLE001
            probs.append(f"update{args} returned {got!r}; expected {want}" if got is not unset
                         else f"update{args} raised {type(e).__name__}: {e}")
            continue
        if not ok:
            probs.append(f"update{args} returned {got}; expected {want}")
    return probs


def test_choose(choose_action) -> list[str]:
    probs = []
    rng = np.random.default_rng(0)

    def draws(q, eps, n):
        out = []
        for _ in range(n):
            a = choose_action(np.array(q, float), eps, rng)
            if isinstance(a, (bool, np.bool_)) or not float(a).is_integer() or not 0 <= int(a) < len(q):
                raise ValueError(f"returned {a!r} for {len(q)} Q-values; return an index from 0 to {len(q) - 1}")
            out.append(int(a))
        return np.array(out)

    def share(d, i):
        return float(np.mean(d == i))
    try:
        d = draws([0.0, 3.0, 1.0], 0.0, 200)
        e = draws([-5.0, -1.0, -3.0], 0.0, 200)
        if np.any(d != 1) or np.any(e != 1):
            probs.append("with epsilon = 0, choose_action must always return the index of the highest Q-value "
                         "(also when every Q-value is negative)")
        d = draws([2.0, 0.0, 2.0], 0.0, 600)
        e = draws([1.0, 4.0, 4.0, 0.0, 4.0], 0.0, 900)
        if (np.any(d == 1) or not 0.4 <= share(d, 0) <= 0.6
                or set(e.tolist()) - {1, 2, 4} or min(share(e, i) for i in (1, 2, 4)) < 0.25):
            probs.append("with epsilon = 0 and a tie for the highest Q-value, choose among the tied indices "
                         "with equal probability")
        d = draws([5.0, 0.0, 0.0, 0.0], 1.0, 4000)
        if any(not 0.21 <= share(d, i) <= 0.29 for i in range(4)):
            probs.append("with epsilon = 1, every index should be chosen with equal probability")
        d = draws([5.0, 0.0, 0.0, 0.0], 0.2, 6000)
        if not 0.82 <= share(d, 0) <= 0.88 or any(not 0.03 <= share(d, i) <= 0.07 for i in (1, 2, 3)):
            probs.append(f"with epsilon = 0.2 and 4 cells, the best cell should be chosen with probability "
                         f"1 - 0.2 + 0.2/4 = 0.85 and each other cell with 0.2/4 = 0.05; yours chose them "
                         f"{', '.join(f'{share(d, i):.2f}' for i in range(4))} of the time")
    except NotImplementedError:
        probs.append("choose_action is not written yet")
    except Exception as e:  # noqa: BLE001
        probs.append(f"choose_action raised {type(e).__name__}: {e}")
    return probs
