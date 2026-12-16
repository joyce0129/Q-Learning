"""Pictures of boards: the situations of the hidden cells, and a trained table playing a game."""
from __future__ import annotations

import numpy as np

from .env import MinesweeperEnv
from .evaluate import CONDITIONS, board_seeds
from .situation import situations

NUM_COLOURS = {1: "#1f4fbf", 2: "#1d7a1d", 3: "#c0392b", 4: "#4b2a8a", 5: "#7b241c", 6: "#117a7a", 7: "#222", 8: "#666"}


def draw_board(ax, obs, values=None, names=None, chosen=None, mines=None, show_names=None, title=None):
    """Draw one board on a matplotlib axis.

    obs      the observation (hidden cells < 0, revealed cells show their number)
    values   optional Q-value of every hidden cell (flat index -> value): colours the hidden cells
             (red -1 to green +1; values beyond that range get the end colour)
    names    optional situation of every hidden cell (flat index -> text)
    chosen   optional flat index of the cell the agent picks next (outlined)
    mines    optional boolean array of mine cells, drawn at the end of a game
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import Normalize
    obs = np.asarray(obs)
    h, w = obs.shape
    cmap, norm = plt.get_cmap("RdYlGn"), Normalize(-1, 1)
    if show_names is None:
        show_names = w <= 6
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    fs = max(5, 15 - w)
    for i in range(h * w):
        r, c = divmod(i, w)
        v = obs[r, c]
        if v >= 0:
            face = "#e9e9e9"
        elif values is not None and i in values:
            face = cmap(norm(values[i]))
        else:
            face = "#9aa3ad"
        ax.add_patch(plt.Rectangle((c, r), 1, 1, facecolor=face, edgecolor="white", lw=1.5))
        if v > 0:
            ax.text(c + 0.5, r + 0.55, str(v), ha="center", va="center", fontsize=fs + 3, weight="bold",
                    color=NUM_COLOURS.get(int(v), "black"))
        elif v < 0:
            if mines is not None and mines[i]:
                ax.add_patch(plt.Circle((c + 0.5, r + 0.5), 0.28, color="black"))
            elif show_names and names is not None and i in names:
                lab = names[i].replace(" ", "\n")
                ax.text(c + 0.5, r + 0.5, lab, ha="center", va="center", fontsize=max(7, fs - 1 - lab.count("\n")))
            elif values is not None and i in values and w <= 6:
                ax.text(c + 0.5, r + 0.5, f"{values[i]:+.2f}", ha="center", va="center", fontsize=fs - 3)
    if chosen is not None:
        r, c = divmod(int(chosen), w)
        ax.add_patch(plt.Rectangle((c + 0.04, r + 0.04), 0.92, 0.92, fill=False, edgecolor="black", lw=3))
    if title:
        ax.set_title(title, fontsize=10)


def _new_board(size, mines, seed):
    env = MinesweeperEnv(size, size, mines, max_steps=size * size)
    obs, _ = env.reset(seed=seed)
    return env, obs


def show_situations(size: int = 5, mines: int = 5, seed: int = 0, table=None, initial_value: float = 0.0):
    """A fresh board (after the opening) with every hidden cell labelled by its situation.
    With table= (a dict of Q-values, e.g. result.table()), hidden cells are also coloured by Q-value."""
    import matplotlib.pyplot as plt
    env, obs = _new_board(size, mines, seed)
    cells, names = situations(obs)
    nm = {int(c): s for c, s in zip(cells, names)}
    vals = {int(c): table.get(s, initial_value) for c, s in zip(cells, names)} if table is not None else None
    fig, ax = plt.subplots(figsize=(1.1 * size + 0.6, 1.1 * size + 0.6))
    draw_board(ax, obs, values=vals, names=nm, show_names=True,
               title=f"{size}x{size}, {mines} mines: the situation of each hidden cell")
    plt.show()
    print("Situations on this board:", ", ".join(sorted(set(names))))


def play_greedy(table, initial_value, condition="10x10-med", game=0, seed=0, base_seed=2026):
    """Play one game with a table, greedily (no exploration). Returns a list of frames."""
    h, w, m = CONDITIONS[condition]
    env = MinesweeperEnv(h, w, m, max_steps=h * w)
    obs, info = env.reset(seed=board_seeds(condition, game + 1, base_seed)[game])
    rng = np.random.default_rng(seed)
    frames = []
    while not env.done:
        cells, names = situations(obs)
        q = np.array([table.get(s, initial_value) for s in names])
        best = np.flatnonzero(q == q.max())
        j = int(rng.choice(best))
        frames.append({"obs": obs.copy(), "values": {int(c): float(v) for c, v in zip(cells, q)},
                       "names": {int(c): s for c, s in zip(cells, names)}, "chosen": int(cells[j]),
                       "situation": names[j], "q": float(q[j]), "ties": len(best)})
        obs, _, _, _, info = env.step(int(cells[j]))
    avail = info["safe_total"] - info["opening"]
    prog = 1.0 if avail == 0 else (info["safe_revealed"] - info["opening"]) / avail
    frames.append({"obs": obs.copy(), "mines": env.mine.copy(), "won": bool(env.won), "progress": prog})
    return frames


def _frame_title(f, k, n):
    if "mines" in f:
        return (f"end: {'won' if f['won'] else 'hit a mine'}, cleared {f['progress']:.0%} of the safe cells "
                "beyond the opening")
    tie = f" (tied with {f['ties'] - 1} other{'s' if f['ties'] > 2 else ''})" if f["ties"] > 1 else ""
    return f"move {k + 1} of {n - 1}: picks '{f['situation']}', Q = {f['q']:+.2f}{tie}"


def _draw_frame(ax, f, title):
    """A move of the game: hidden cells coloured by Q-value (with the value written on boards up to 6x6)."""
    draw_board(ax, f["obs"], values=f.get("values"), chosen=f.get("chosen"), mines=f.get("mines"),
               show_names=False, title=title)


def _in_colab() -> bool:
    import sys
    return "google.colab" in sys.modules


def watch(table, initial_value=0.0, condition="10x10-med", game=0, step=None, slider=None):
    """Watch a table play one game, greedily (no exploration). Hidden cells are coloured by their
    Q-value (green: the table expects to win, red: to lose; on boards up to 6x6 the value is written
    in the cell); the outlined cell is the move it makes. In Colab it uses a slider; elsewhere
    (Jupyter, VS Code, where sliders do not always appear) it draws up to 12 moves spread over the
    game. slider=True or False forces either. step=k draws move k only (a static picture, which is
    also what survives in a saved notebook)."""
    import matplotlib.pyplot as plt
    frames = play_greedy(table, initial_value, condition, game)
    n = len(frames)
    size = frames[0]["obs"].shape[1]
    fsz = min(7.5, 0.6 * size + 1.5)

    def draw(k):
        f = frames[k]
        fig, ax = plt.subplots(figsize=(fsz, fsz))
        _draw_frame(ax, f, _frame_title(f, k, n))
        plt.show()
    if step is not None:
        draw(min(max(step, 0), n - 1))
        return
    if slider is None:
        slider = _in_colab()
    try:
        if not slider:
            raise ImportError
        from ipywidgets import IntSlider, interact
        interact(draw, k=IntSlider(min=0, max=n - 1, step=1, value=0, description="move",
                                   continuous_update=False))
    except ImportError:
        pick = sorted(set(np.linspace(0, n - 1, min(n, 12)).round().astype(int).tolist()))   # at most 12 moves
        cols = min(4, len(pick))
        rows = -(-len(pick) // cols)
        fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 3.4 * rows), squeeze=False)
        for j, ax in enumerate(axes.flat):
            if j < len(pick):
                k = pick[j]
                _draw_frame(ax, frames[k], _frame_title(frames[k], k, n))
            else:
                ax.axis("off")
        plt.tight_layout()
        plt.show()
