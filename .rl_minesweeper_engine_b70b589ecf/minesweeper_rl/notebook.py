"""Everything the notebooks call: train tables with a protocol, compare and plot them, look inside
a table, watch it play, and check your work before you upload.

Your choose_action and update are the ones defined in the notebook (the Part 1(a) cell);
re-run that cell after you change it.
"""
from __future__ import annotations

import copy
import time

import numpy as np

from .bands import BAND_MARKS, HEADLINE_BANDS, duel_band, headline_marks
from .evaluate import CONDITIONS, evaluate
from .learner_tests import test_choose, test_update
from .nbsubmit import extract_learner, extract_protocol
from .protocol import check_protocol, coverage as _coverage, greedy_policy, run as _run
from .viz import draw_board, show_situations, watch  # noqa: F401  (for the notebook)

__all__ = ["np", "CONDITIONS", "EXAMPLE_PROTOCOL", "SWITCH_PROTOCOL", "protocol", "run", "Result", "compare",
           "plot_training", "check_learner", "estimate_band", "bands", "final_check", "show_situations", "watch",
           "draw_board", "KitError", "duel_network", "checkpoint_duel", "duel_arena", "save_duel_entry"]

class KitError(RuntimeError):
    """A mistake the notebook can explain in one sentence. Jupyter and Colab show only the message
    (in red), not a traceback, so a first-time student sees what to do rather than a wall of code."""

    def _render_traceback_(self):
        return [f"\x1b[1;31mProblem:\x1b[0m {self}"]


PUBLIC_SEED = 2026
SCORED = ("4x4-med", "10x10-easy", "10x10-med", "10x10-hard")
TEN = ("10x10-easy", "10x10-med", "10x10-hard")

EXAMPLE_PROTOCOL = {"games": 5000, "epsilon": 0.1, "alpha": 0.5, "initial_value": 0.0,
                    "boards": [{"size": 4, "mines": [3, 3]}]}
SWITCH_PROTOCOL = {"games": 20000, "epsilon": 0.1, "alpha": "1/n", "initial_value": 0.0,
                   "boards": [{"size": 4, "mines": [6, 6]}],
                   "switch_at": 10000, "boards_after": [{"size": 4, "mines": [2, 2]}]}


def protocol(base=None, **changes) -> dict:
    """A copy of a protocol with some fields changed, e.g. protocol(EXAMPLE_PROTOCOL, epsilon=0.5).
    Use remove=["switch_at", "boards_after"] to delete fields."""
    p = copy.deepcopy(base if base is not None else EXAMPLE_PROTOCOL)
    remove = changes.pop("remove", [])
    for k in [remove] if isinstance(remove, str) else remove:
        p.pop(k, None)
    p.update(copy.deepcopy(changes))
    probs = check_protocol(p)
    if probs:
        raise KitError("this protocol is not valid: " + "; ".join(probs))
    return p


def _learner():
    import __main__
    c, u = getattr(__main__, "choose_action", None), getattr(__main__, "update", None)
    if c is None or u is None:
        raise KitError("choose_action and update are not defined yet: run the Part 1(a) cell first")
    return c, u


def check_learner():
    """Run the Part 1(a) tests on your choose_action and update (the grader runs the same tests)."""
    _check_learner()


def _check_learner() -> bool:
    c, u = _learner()
    ok = True
    for name, probs in (("choose_action", test_choose(c)), ("update", test_update(u))):
        if not probs:
            print(f"{name}: passes its Part 1(a) tests.")
        elif any("not written yet" in p for p in probs):
            print(f"{name}: not written yet.")
            ok = False
        else:
            print(f"{name}: not yet. The tests found:")
            for p in probs:
                print("  - " + p)
            ok = False
    if ok:
        print("Both functions pass: you can run the experiments.")
    return ok


class Result:
    """The tables trained by run(): one per seed, with their training history and scores."""

    def __init__(self, label, protocol, runs, scored):
        self.label, self.protocol, self.runs, self.scored = label, protocol, runs, scored

    def __repr__(self):
        return (f"<Result '{self.label}': {len(self.runs)} seed(s). Try r.summary(), r.show_table(), "
                f"plot_training(r), compare(r, ...)>")

    # ---- numbers
    def win_rates(self, condition):
        return np.array([r["scores"][condition][0] for r in self.runs])

    def progress(self, condition):
        return np.array([r["scores"][condition][1] for r in self.runs])

    def training_win_rate(self, last=None):
        """Share of training games won, per seed (all games, or only the last `last`)."""
        return np.array([np.mean([h[2] for h in (r["history"][-last:] if last else r["history"])])
                         for r in self.runs])

    def headline(self):
        """The Part 2 headline: mean progress over the three 10x10 conditions (per seed)."""
        if not all(c in self.scored for c in TEN):
            raise KitError("score all three 10x10 conditions to get the headline")
        return np.mean([self.progress(c) for c in TEN], axis=0)

    def summary(self):
        n = len(self.runs)
        print(f"{self.label}: {n} seed{'s' if n > 1 else ''}, mean (lowest to highest seed)")
        print("  (rows after 'while training': each finished table, played greedily)")
        t = self.training_win_rate()
        print(f"  {'while training':<15} win rate {t.mean():.3f} ({t.min():.3f} to {t.max():.3f})")
        for c in self.scored:
            w, p = self.win_rates(c), self.progress(c)
            print(f"  {c:<15} win rate {w.mean():.3f} ({w.min():.3f} to {w.max():.3f})   "
                  f"progress {p.mean():.3f} ({p.min():.3f} to {p.max():.3f})")
        if all(c in self.scored for c in TEN):
            h = self.headline()
            print(f"  10x10 headline  {h.mean():.3f} ({h.min():.3f} to {h.max():.3f})")

    # ---- the tables
    def table(self, seed=0) -> dict:
        """The Q-table of one seed, as a dict {situation: Q-value}."""
        return dict(self.runs[seed]["Q"])

    def updates(self, seed=0) -> dict:
        """How often each situation was updated, as a dict {situation: count}."""
        return dict(self.runs[seed]["N"])

    def show_table(self, seed=0, top=15, sort="updates"):
        """The most-updated situations of one seed's table (sort="q" sorts by Q-value instead)."""
        Q, N = self.runs[seed]["Q"], self.runs[seed]["N"]
        key = (lambda s: -N[s]) if sort == "updates" else (lambda s: -Q[s])
        rows = sorted(Q, key=key)
        print(f"{self.label}, seed {seed}: {len(Q)} situations in the table" + (f"; the first {top}:" if top else ":"))
        shown = rows[:top] if top else rows
        wd = max([9] + [len(s) for s in shown])
        print(f"  {'situation':<{wd}} {'Q-value':>8} {'updates':>9}")
        for s in shown:
            print(f"  {s:<{wd}} {Q[s]:>+8.3f} {N[s]:>9,}")

    def lookup(self, situation):
        """One situation's Q-value and update count in every seed's table."""
        q0 = float(self.protocol["initial_value"])
        print(f"'{situation}' in {self.label}:")
        for k, r in enumerate(self.runs):
            n = r["N"].get(situation, 0)
            print(f"  seed {k}: Q = {r['Q'].get(situation, q0):+.3f}, updated {n:,} time{'s' if n != 1 else ''}"
                  + ("" if n else " (never: it keeps the initial value)"))

    def history(self, seed=0):
        """One row per training game: (board size, mines, won, progress)."""
        return list(self.runs[seed]["history"])

    def watch(self, seed=0, condition="10x10-med", game=0, step=None, slider=None):
        """Watch one seed's table play a game (see the board viewer section)."""
        watch(self.runs[seed]["Q"], float(self.protocol["initial_value"]), condition, game, step, slider)


def run(protocol, seeds=3, eval_games=200, score=SCORED, coverage=False, label=None, verbose=True) -> Result:
    """Train one table per seed with your choose_action and update, then score each table greedily
    (no exploration) on public boards. Returns a Result.

    eval_games  games per scored condition (use 1000 for Part 1 comparisons)
    score       conditions to score: 4x4-easy (2 mines), 4x4-med (3), 4x4-hard (4),
                6x6-easy/-med/-hard, 10x10-easy (12), 10x10-med (20), 10x10-hard (28)
    coverage    also report how often each table has updated the situations it meets on 10x10-med
    """
    probs = check_protocol(protocol) if isinstance(protocol, dict) else ["a protocol is a dictionary"]
    if probs:
        raise KitError("this protocol is not valid: " + "; ".join(probs))
    score = (score,) if isinstance(score, str) else tuple(score)
    bad = [c for c in score if c not in CONDITIONS]
    if bad:
        raise KitError(f"unknown condition {', '.join(bad)}; choose from {', '.join(CONDITIONS)}")
    choose, upd = _learner()
    label = label or _describe(protocol)
    p = copy.deepcopy(protocol)
    runs = []
    if verbose:
        print(f"{label}: training {seeds} table{'s' if seeds > 1 else ''} ...", flush=True)
    for seed in range(seeds):
        t0 = time.time()
        try:
            Q, N, hist = _run(p, seed, choose, upd)
        except NotImplementedError as e:
            raise KitError(f"your learner is not finished yet ({e}). Write choose_action and update in the "
                           "Part 1(a) cell, run it, and run the test cell below it before the experiments.") from None
        r = {"Q": Q, "N": N, "history": hist, "scores": {}}
        pol = greedy_policy(Q, p["initial_value"], seed=seed)
        for c in score:
            ev = evaluate(pol, c, eval_games, base_seed=PUBLIC_SEED)
            r["scores"][c] = (ev.win_rate, ev.progress)
        if verbose:
            sc = ", ".join(f"{c} {'win rate' if c.startswith(('4x4', '6x6')) else 'progress'} "
                           f"{r['scores'][c][0] if c.startswith(('4x4', '6x6')) else r['scores'][c][1]:.3f}"
                           for c in score)
            print(f"seed {seed}: {p['games']:,} games in {time.time() - t0:.0f} s, {len(Q):,} situations; {sc}",
                  flush=True)
        if coverage:
            cv = _coverage(Q, N, p["initial_value"])
            r["coverage"] = cv
            print("  situations met on 10x10-med, by how often the table updated them:")
            for k in ("never", "1-9", "10+"):
                print(f"    {k:>5}: {cv['candidates'][k]:6.1%} of hidden cells, {cv['chosen'][k]:6.1%} of cells chosen")
            print("    most common never-updated: " + ", ".join(cv["most_common_never_updated"][:6]))
        runs.append(r)
    res = Result(label, p, runs, score)
    if verbose:
        res.summary()
    return res


def _boards(bs):
    return "+".join(f"{x['size']}x{x['size']}/" + (f"{x['mines'][0]}" if x['mines'][0] == x['mines'][1]
                                                    else f"{x['mines'][0]}-{x['mines'][1]}") for x in bs)


def _describe(p):
    """A short label: ε, α, initial value, games, boards (size/mines) and any switch."""
    e = f"ε={p['epsilon']}" + (f"→{p['epsilon_end']}" if "epsilon_end" in p else "")
    sw = f", then {_boards(p['boards_after'])} from game {p['switch_at']:,}" if "switch_at" in p else ""
    return f"{e}, α={p['alpha']}, Q0={p['initial_value']}, {p['games']:,} games on {_boards(p['boards'])}{sw}"


def _flat(results):
    out = []
    for r in results:
        out += list(r.values()) if isinstance(r, dict) else [r]
    if not out:
        raise KitError("there are no results here yet: run the experiment cell above first, "
                           "and check that it finished without an error")
    return out


def compare(*results):
    """One block per Result: training win rate and each score, as mean (lowest to highest seed).
    Accepts Results or dictionaries of them: compare(eps_runs) works too."""
    results = _flat(results)
    cond = [c for c in results[0].scored if all(c in r.scored for r in results)]
    if not cond:
        print("(these results were scored on different conditions; only training win rates are compared)")
    for r in results:
        t = r.training_win_rate()
        print(r.label)
        print(f"    while training     win rate {t.mean():.3f} ({t.min():.3f} to {t.max():.3f})")
        for c in cond:
            win = c.startswith(("4x4", "6x6"))
            v = r.win_rates(c) if win else r.progress(c)
            print(f"    {c:<18} {'win rate' if win else 'progress'} {v.mean():.3f} ({v.min():.3f} to {v.max():.3f})")
        if all(c in cond for c in TEN):
            h = r.headline()
            print(f"    10x10 headline     progress {h.mean():.3f} ({h.min():.3f} to {h.max():.3f})")


def _rolling(x, k):
    x = np.asarray(x, float)
    k = max(1, min(k, len(x)))
    c = np.cumsum(np.insert(x, 0, 0.0))
    return (c[k:] - c[:-k]) / k


def plot_training(*results, window=500, title=None):
    """Training win rate (share of the last `window` games won) against games played: one colour
    per Result, a thin line per seed and a thick line for the mean over seeds."""
    import matplotlib.pyplot as plt
    results = _flat(results)
    window = max(1, min(int(window), min(len(run["history"]) for r in results for run in r.runs)))
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, r in enumerate(results):
        col = f"C{i}"
        curves = [_rolling([h[2] for h in run["history"]], window) for run in r.runs]
        x = np.arange(window, window + len(curves[0]))
        for c in curves:
            ax.plot(x, c, color=col, lw=0.6, alpha=0.35)
        ax.plot(x, np.mean(curves, axis=0), color=col, lw=2, label=r.label)
        if "switch_at" in r.protocol:
            ax.axvline(r.protocol["switch_at"], color="grey", ls=":", lw=1)
    ax.set_xlabel("training game")
    ax.set_ylabel(f"win rate while training\n(last {window:,} games)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, fontsize=8)
    if title:
        ax.set_title(title)
    fig.tight_layout()
    plt.show()


def estimate_band(protocol, eval_games=150):
    """One training run of a protocol with your learner, scored on public 10x10 boards, and the
    Part 2(b) band it would get. The grader averages five runs on secret boards."""
    r = run(protocol, seeds=1, eval_games=eval_games, score=TEN, label="estimate", verbose=False)
    h = float(r.headline()[0])
    for c in TEN:
        print(f"  {c:<11} progress {r.progress(c)[0]:.3f}")
    print(f"  10x10 headline = {h:.1%}  ->  Part 2(b) band: about {headline_marks(h)}/15")
    print("  (one run on public boards with your learner; the grader averages five runs on secret boards,\n"
          "   with its own correct learner)")


def bands():
    """The Part 2(b) bands."""
    edges = [e for e, _ in HEADLINE_BANDS]
    for (lo, pts), hi in zip(HEADLINE_BANDS, [None] + edges[:-1]):
        print(f"  {lo:.0%}{' and up' if hi is None else f' to {hi:.0%}'}: {pts}/15")


def _cell_history():
    """The cells run so far in this session (IPython keeps them in In), newest last."""
    try:
        ip = get_ipython()  # noqa: F821  (defined inside Jupyter and Colab)
        return [s for s in ip.user_ns.get("In", []) if s]
    except NameError:
        return []


def _saved_notebook():
    """The Parts 1-2 notebook as it is saved: what the grader will read. Returns (notebook, where)."""
    from pathlib import Path
    from .nbsubmit import is_parts12, load_notebook
    try:
        from google.colab import _message          # Colab: ask the page for the open notebook
        nb = _message.blocking_request("get_ipynb", timeout_sec=60)["ipynb"]
        return nb, "the notebook open in Colab"
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return None, "Colab did not hand over the notebook"
    cands = []
    for f in Path.cwd().glob("*.ipynb"):
        try:
            nb = load_notebook(f)
            if is_parts12(nb):
                cands.append((f.stat().st_mtime, f, nb))
        except (ValueError, OSError):
            continue
    if not cands:
        return None, "no saved Parts 1-2 notebook in this folder"
    _, f, nb = max(cands, key=lambda x: x[0])
    return nb, f"{f.name} as last saved (save first: Ctrl+S, or Cmd+S on a Mac)"


def _check_saved_learner(cells):
    """Run the Part 1(a) cell on its own, as the grader does, and test it."""
    src, notes = extract_learner(cells)
    if src is None:
        return ["the grader finds no cell defining both choose_action and update: " + "; ".join(notes)]
    probs = [n for n in notes]
    ns = {}
    try:
        exec(compile(src, "<Part 1(a) cell>", "exec"), ns)
    except Exception as e:  # noqa: BLE001
        return probs + [f"the Part 1(a) cell, run on its own as the grader runs it, fails: {type(e).__name__}: {e}"]
    t = test_update(ns["update"]) + test_choose(ns["choose_action"])
    if any("NameError" in x for x in t):
        t.append("a NameError means the cell uses something defined in another cell: move it into the Part 1(a) cell")
    return probs + t


def final_check():
    """Run before you download and upload the notebook: it checks the SAVED notebook, the way the grader reads it."""
    import __main__
    from .nbsubmit import code_cells, unanswered
    ok = True
    nb, where = _saved_notebook()
    if nb is None:
        print(f"[!] Could not read the saved notebook ({where}); checking the cells you ran instead.\n"
              "    This cannot check your answers or what you saved, so it will not say Ready.\n")
        cells = _cell_history()
        ok = False
    else:
        print(f"Checking {where}.\n")
        cells = code_cells(nb)
    print("1. Part 1(a): your learner, as the grader reads it")
    probs = _check_saved_learner(cells) if cells else ["no cells to read"]
    if probs:
        ok = False
        for x in probs:
            print("  - " + x)
    else:
        print("  passes the Part 1(a) tests.")
    print("\n2. Part 2(b): MY_PROTOCOL, as the grader reads it")
    p, pp = extract_protocol(cells) if cells else (None, ["no cells to read"])
    probs = pp + (check_protocol(p) if p is not None else [])
    live = getattr(__main__, "MY_PROTOCOL", None)
    if p is not None and live is not None and live != p:
        probs.append("the MY_PROTOCOL in the saved notebook differs from the one you last ran: run its cell, save, "
                     "and run this check again")
    if probs:
        ok = False
        print("  " + "; ".join(probs))
    else:
        print(f"  valid: {_describe(p)}")
    if nb is not None:
        print("\n3. Answers")
        empty, seen = unanswered(nb)
        missing = [q for q in ("1(b)", "1(c)", "1(d)", "1(e)", "2(a)", "2(b)", "AI") if q not in seen]
        if empty or missing:
            ok = False
            if empty:
                print("  still empty: " + ", ".join(empty))
            if missing:
                print("  answer label not found (keep the bold 'Answer ...' line at the top of each answer cell): "
                      + ", ".join(missing))
        else:
            print("  every answer cell has text.")
    if ok and p is not None:
        print("\n4. Your Part 2(b) band, estimated (one training run of MY_PROTOCOL: this can take a few minutes)")
        try:
            estimate_band(p)
        except RuntimeError as e:
            print("  " + str(e))
    print("\n" + ("Ready." if ok else "Fix the points above, save, and run this cell again."))
    print("Change nothing after this check (if you do: Runtime > Run all, then this check again).\n"
          "Then save the notebook WITH its outputs (Colab: File > Download > Download .ipynb; Jupyter: File > Save)\n"
          "and upload the .ipynb file to Quercus, together with any Mine Duel files, in ONE submission.")


# ------------------------------------------------------------------ Mine Duel (needs PyTorch)
DUEL_DIR = "my_duel_entry"           # the saved run: model_duel.json, weights_duel.pt, train_log_duel.csv


def _close_run():
    from . import training
    if training._RUN is not None:                 # release the log file (Windows cannot delete an open file)
        training._RUN.fh.close()
        training._RUN = None


def duel_network(spec, new_run=False, log="train_log_duel.csv"):
    """The network for this run. Continues the saved run (DUEL_DIR, or an uploaded mine_duel.zip after
    Colab wiped its files) unless new_run=True, which deletes the saved run and the log and starts again."""
    import json
    import shutil
    import zipfile
    from pathlib import Path
    import torch
    from .policy_net import build_policy
    _close_run()
    d, logp = Path(DUEL_DIR), Path(log)
    if new_run:
        for f in (logp, d / "weights_duel.pt", d / "model_duel.json", d / "train_log_duel.csv"):
            if f.exists():
                f.unlink()
        print("A new run: a fresh network and an empty training log.")
        return build_policy(spec)
    if not (d / "weights_duel.pt").exists() and Path("mine_duel.zip").exists():
        d.mkdir(exist_ok=True)
        with zipfile.ZipFile("mine_duel.zip") as z:
            for n in ("model_duel.json", "weights_duel.pt", "train_log_duel.csv"):
                if n in z.namelist():
                    (d / n).write_bytes(z.read(n))
        print("Restored the run saved in mine_duel.zip.")
    if not logp.exists() and (d / "train_log_duel.csv").exists():
        shutil.copy(d / "train_log_duel.csv", logp)
    net = build_policy(spec)
    if not logp.exists():
        print("A new run: a fresh network and an empty training log.")
        return net
    w = d / "weights_duel.pt"
    saved = json.loads((d / "model_duel.json").read_text()) if (d / "model_duel.json").exists() else None
    if not w.exists() or saved != spec:
        raise KitError(f"{log} holds an earlier run, but no saved network with this SPEC is in {DUEL_DIR}/. "
                           "Set NEW_RUN = True to start again (this deletes the old log), or restore the old SPEC.")
    net.load_state_dict(torch.load(w, map_location="cpu", weights_only=True))
    rows = logp.read_text().splitlines()
    done = rows[-1].split(",")[0] if len(rows) > 1 else "0"
    print(f"Continuing the saved run ({int(done):,} decisions so far). Set NEW_RUN = True to start again.")
    return net


def checkpoint_duel(net, log="train_log_duel.csv", folder=None):
    """Save the network and a copy of the log in DUEL_DIR, so a restart can continue the run."""
    import json
    import shutil
    from pathlib import Path
    import torch
    d = Path(folder or DUEL_DIR)
    d.mkdir(exist_ok=True)
    (d / "model_duel.json").write_text(json.dumps(net.spec, indent=1))
    torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, d / "weights_duel.pt")
    if Path(log).exists():
        shutil.copy(log, d / "train_log_duel.csv")


def _smoke(net):
    """The tournament's admission game: one game against the random bot, timed on one thread."""
    import torch
    from .duel import DuelGame, play_match, random_bot
    from .policy_net import as_duel_policy
    pol, spent = as_duel_policy(net), [0.0, 0]

    def timed(obs, legal):
        t0 = time.perf_counter()
        a = pol(obs, legal)
        spent[0] += time.perf_counter() - t0
        spent[1] += 1
        return a
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        g = DuelGame(10, 10, 20)
        play_match(timed, random_bot(0), g, 12345)
    finally:
        torch.set_num_threads(threads)
    return 1000 * spent[0] / max(spent[1], 1), g.forfeit == 0


def duel_arena(net, boards=20, size=10, mines=20):
    """Play your network against the three house bots on public boards (both sides of each board),
    estimate your Mine Duel band, and time it. Takes a few minutes (the oracle bot thinks hard)."""
    import torch
    from duel_arena import h2h
    from .duel import oracle_bot, random_bot, rules_bot
    from .policy_net import as_duel_policy
    from .submission import MAX_MS_PER_MOVE
    boards = max(2, int(boards))
    net = copy.deepcopy(net).cpu().eval()
    pol = as_duel_policy(net)
    print(f"{size}x{size}, {mines} mines, {boards} boards x 2 sides (the tournament plays 10x10 with 20 mines)", flush=True)
    res = {}
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for name, mk in (("random bot", random_bot), ("rules bot", rules_bot), ("oracle bot", oracle_bot)):
            w, d, l, m, se = h2h(lambda k: pol, lambda k, mk=mk: mk(k), boards, size, mines)
            res[name] = m
            print(f"  vs {name:<10}  win {w:5.1%}  draw {d:5.1%}  loss {l:5.1%}   margin {m:+6.2f} ± {se:.2f}", flush=True)
    finally:
        torch.set_num_threads(threads)
    b = duel_band(res["rules bot"], res["oracle bot"])
    print(f"  Mine Duel band: about '{b}' -> {BAND_MARKS[b]}/15")
    ms, illegal = _smoke(net)
    print(f"  speed: {ms:.1f} ms per move on one thread (the tournament refuses entries above {MAX_MS_PER_MOVE} ms)")
    if illegal:
        print("  [!] your network played an illegal action: the tournament will refuse it")


def _duel_notebook():
    """This Mine Duel notebook as JSON text (Colab: the open notebook; Jupyter: the newest saved one here), or None."""
    import json
    from pathlib import Path
    from .nbsubmit import is_duel, load_notebook
    try:
        from google.colab import _message
        return json.dumps(_message.blocking_request("get_ipynb", timeout_sec=60)["ipynb"])
    except ImportError:
        pass
    except Exception:  # noqa: BLE001
        return None
    cands = []
    for f in Path.cwd().glob("*.ipynb"):
        try:
            if is_duel(load_notebook(f)):
                cands.append((f.stat().st_mtime, f))
        except (ValueError, OSError):
            continue
    return max(cands)[1].read_text(encoding="utf-8") if cands else None


def save_duel_entry(net, log="train_log_duel.csv", folder=DUEL_DIR):
    """Write model_duel.json, weights_duel.pt and the training log to `folder`, run the tournament's
    admission checks, and zip them as mine_duel.zip (downloaded automatically in Colab)."""
    import zipfile
    from pathlib import Path
    from .submission import MAX_MS_PER_MOVE, MIN_DECISIONS, MIN_GAMES, validate_entry
    if not Path(log).exists():
        print(f"[FAIL] there is no training log ({log}): run the training cell first")
        return
    net = copy.deepcopy(net).cpu().eval()
    checkpoint_duel(net, log, folder)
    out = Path(folder)
    probs, facts = validate_entry(out, require_duel=True, code_required=False)
    dec, games = facts.get("duel_decisions", 0), facts.get("duel_games", 0)
    if dec < MIN_DECISIONS or games < MIN_GAMES:
        probs.append(f"the log records {dec:,} decisions and {games:,} games; the tournament enters only runs with "
                     f"at least {MIN_DECISIONS:,} decisions and {MIN_GAMES} games")
    ms, illegal = _smoke(net)
    if illegal:
        probs.append("your network played an illegal action in the admission game: the tournament will refuse it")
    if ms > MAX_MS_PER_MOVE:
        probs.append(f"{ms:.1f} ms per move is over the {MAX_MS_PER_MOVE} ms limit: the tournament will refuse it")
    zpath = Path("mine_duel.zip")
    nb_text = _duel_notebook()
    if nb_text is None:
        probs.append("could not read this notebook to put it in the zip (in Jupyter, save it first, then run this cell again)")
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("model_duel.json", "weights_duel.pt", "train_log_duel.csv"):
            z.write(out / n, n)
        if nb_text is not None:
            z.writestr("Mine_Duel.ipynb", nb_text)
    for p in probs:
        print("[FAIL] " + p)
    print(f"wrote {zpath} ({zpath.stat().st_size / 2**20:.1f} MB): {dec:,} decisions, {games:,} games, "
          f"{ms:.1f} ms per move. " + ("The tournament would refuse this entry as it stands." if probs else
                                       "All the tournament's admission checks pass."))
    print("Upload mine_duel.zip (it holds this notebook too) in the same Quercus submission as RL_Minesweeper.ipynb.\n"
          "Re-run this cell after any further training: the zip is a snapshot.")
    try:
        from google.colab import files
    except ImportError:
        print(f"The zip is at {zpath.resolve()}")
        return
    try:
        files.download(str(zpath))
        print("If no download appeared, open the Files pane (folder icon, left) and download mine_duel.zip from there.")
    except Exception:  # noqa: BLE001
        print("The automatic download failed: open the Files pane (folder icon, left) and download mine_duel.zip.")
