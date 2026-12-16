"""Train Q-tables with a protocol and score them.

    python run_protocol.py protocol_example.json --learner my_q_learner.py --seeds 3 --out runs/example

The command-line version of the notebook's run(). The learner file holds your choose_action and
update (copy them from the notebook's Part 1(a) cell). For each seed this trains one table,
then plays it greedily (no exploration) on public boards. It writes, per seed:
    history_<seed>.csv   one row per training game: size, mines, won, progress
    table_<seed>.csv     every situation the table holds: its Q-value and update count
and curve.png, the training win rate over games for every seed (needs matplotlib).
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from minesweeper_rl.evaluate import evaluate  # noqa: E402
from minesweeper_rl.protocol import coverage, greedy_policy, load_protocol, run  # noqa: E402

PUBLIC_SEED = 2026
SCORED = ["4x4-med", "10x10-easy", "10x10-med", "10x10-hard"]


def load_learner(path):
    spec = importlib.util.spec_from_file_location("learner", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.choose_action, mod.update


def rolling(x, k):
    x = np.asarray(x, float)
    k = max(1, min(k, len(x)))
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("protocol")
    ap.add_argument("--seeds", type=int, default=3, help="how many tables to train (seeds 0, 1, ...)")
    ap.add_argument("--out", default=None, help="folder for histories, tables and the plot")
    ap.add_argument("--eval-games", type=int, default=200, help="games per scored condition")
    ap.add_argument("--score", default=",".join(SCORED),
                    help="conditions to score, e.g. 4x4-easy (2 mines), 4x4-med (3), 4x4-hard (4), 10x10-med")
    ap.add_argument("--coverage", action="store_true",
                    help="also report how often the table knows the situations it meets on 10x10-med")
    ap.add_argument("--learner", required=True, help="a .py file defining choose_action and update")
    a = ap.parse_args()
    from minesweeper_rl.evaluate import CONDITIONS
    bad = [c.strip() for c in a.score.split(",") if c.strip() and c.strip() not in CONDITIONS]
    if bad:
        sys.exit(f"--score: unknown condition {', '.join(bad)}; choose from {', '.join(CONDITIONS)}")
    if a.seeds < 1 or a.eval_games < 1:
        sys.exit("--seeds and --eval-games must be at least 1")
    p = load_protocol(a.protocol)
    choose, upd = load_learner(a.learner)
    out = Path(a.out) if a.out else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    scored = [c.strip() for c in a.score.split(",") if c.strip()]
    scores = {c: [] for c in scored}
    curves = []
    for seed in range(a.seeds):
        t0 = time.time()
        print(f"seed {seed}: training {p['games']:,} games")
        try:
            Q, N, hist = run(p, seed, choose, upd, show_every=max(p["games"] // 5, 1))
        except NotImplementedError as e:
            sys.exit(f"{a.learner} is not finished yet: {e}")
        print(f"  {time.time() - t0:.0f} s; the table holds {len(Q):,} situations")
        curves.append([h[2] for h in hist])
        if out:
            with open(out / f"history_{seed}.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["game", "size", "mines", "won", "progress"])
                wr.writerows((g + 1, *h[:2], int(h[2]), round(h[3], 4)) for g, h in enumerate(hist))
            with open(out / f"table_{seed}.csv", "w", newline="") as f:
                wr = csv.writer(f)
                wr.writerow(["situation", "q_value", "updates"])
                wr.writerows((s, round(Q[s], 4), N[s]) for s in sorted(Q, key=lambda s: -N[s]))
        if a.coverage:
            cv = coverage(Q, N, p["initial_value"])
            print("  situations met on 10x10-med, by how often the table updated them:")
            for k in ("never", "1-9", "10+"):
                print(f"    {k:>5}: {cv['candidates'][k]:6.1%} of hidden cells, {cv['chosen'][k]:6.1%} of cells chosen")
            print("    most common never-updated situations: " + ", ".join(cv["most_common_never_updated"][:6]))
        pol = greedy_policy(Q, p["initial_value"], seed=seed)
        for c in scored:
            r = evaluate(pol, c, a.eval_games, base_seed=PUBLIC_SEED)
            scores[c].append((r.win_rate, r.progress))
            print("  " + r.row())
    print(f"\nMean over {a.seeds} seed{'s' if a.seeds > 1 else ''} (public boards):")
    for c in scored:
        w = np.array([x[0] for x in scores[c]])
        v = np.array([x[1] for x in scores[c]])
        print(f"  {c:<11} win rate {w.mean():.3f} (seeds {w.min():.3f} to {w.max():.3f})   "
              f"progress {v.mean():.3f} (seeds {v.min():.3f} to {v.max():.3f})")
    ten = [c for c in scored if c.startswith("10x10")]
    if len(ten) == 3:
        head = np.mean([np.mean([x[1] for x in scores[c]]) for c in ten])
        print(f"  10x10 headline (mean of the three 10x10 conditions): {head:.3f}")
    if out:
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            k = max(len(curves[0]) // 50, 1)
            fig, ax = plt.subplots(figsize=(6, 3.5))
            for s, c in enumerate(curves):
                ax.plot(np.arange(k, len(c) + 1), rolling(c, k), lw=1, label=f"seed {s}")
            ax.set_xlabel("training game")
            ax.set_ylabel(f"win rate (last {k:,} games)")
            ax.set_ylim(0, 1)
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(out / "curve.png", dpi=150)
            print(f"wrote {out}/curve.png")
        except ImportError:
            print("(install matplotlib to get curve.png)")


if __name__ == "__main__":
    main()
