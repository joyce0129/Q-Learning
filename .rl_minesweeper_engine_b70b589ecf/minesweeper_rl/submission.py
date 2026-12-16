from __future__ import annotations

import csv
from pathlib import Path

from .training import DUEL_BUDGET, MINE_RANGE, _DUEL_HEADER

MAX_FOLDER_MB = 50
MAX_MS_PER_MOVE = 20      # Mine Duel entries, on the grader: one CPU thread; see the handout
MAX_LOG_MB = 200
UNFINISHED_SLACK = 20_000     # decisions in games still running when training stopped (many parallel envs)
MIN_DECISIONS, MIN_GAMES = 10_000, 500   # below this a run counts as no training (REVIEW / not entered)


def _rows(path: Path):
    if path.stat().st_size > MAX_LOG_MB * 2**20:
        raise ValueError(f"{path.name} is larger than {MAX_LOG_MB} MB")
    csv.field_size_limit(10_000)
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        return list(csv.reader(f))


def check_duel_log(path: Path):
    probs = []
    try:
        rows = _rows(path)
    except (ValueError, csv.Error) as e:
        return [f"{path.name}: unreadable ({e})"], 0, 0
    if not rows or rows[0] != _DUEL_HEADER:
        return [f"{path.name}: header must be {','.join(_DUEL_HEADER)} (write it with DuelTrainingEnv)"], 0, 0
    last_d, last_g, cap = 0, 0, 0
    for k, r in enumerate(rows[1:], start=2):
        try:
            d, g, h, w, m, res = (int(v) for v in r[:6])
            float(r[6]), float(r[7])
        except (ValueError, IndexError):
            if k < len(rows):              # a cut-off last line (training stopped mid-write) is ignored
                probs.append(f"{path.name} line {k}: bad field")
            break
        rng = MINE_RANGE.get((h, w))
        if d < last_d or g != last_g + 1 or rng is None or not max(2, rng[0]) <= m <= rng[1] \
                or res not in (-1, 0, 1):
            probs.append(f"{path.name} line {k}: inconsistent row {r}")
            break
        last_d, last_g, cap = d, g, cap + 2 * h * w     # both players together: at most 2 * cells moves
    if last_d > cap + UNFINISHED_SLACK:
        probs.append(f"{path.name}: {last_d:,} decisions in {last_g:,} games is more than those games can hold")
    return probs, last_d, last_g


# --------------------------------------------------------------- the Mine Duel entry
DUEL_FILES = ["model_duel.json", "weights_duel.pt"]


def _has_duel_code(folder: Path) -> bool:
    """The code that trained the entry: a duel_code/ folder, or the Mine Duel notebook uploaded
    beside the entry (in this folder or the one above it)."""
    if (folder / "duel_code").is_dir():
        return True
    from .nbsubmit import is_duel, load_notebook
    for d in (folder, folder.parent):
        for nbp in d.glob("*.ipynb"):
            try:
                if is_duel(load_notebook(nbp)):
                    return True
            except Exception:  # noqa: BLE001  (a malformed notebook is simply not the duel code)
                continue
    return False


def validate_entry(folder: Path, require_duel: bool = True, load_model: bool = True, code_required: bool = True):
    """Check a Mine Duel entry (model_duel.json, weights_duel.pt, train_log_duel.csv). Returns (problems, facts)."""
    folder = Path(folder)
    probs, facts = [], {}
    if not folder.is_dir():
        return [f"{folder} is not a folder"], facts
    links = [p for p in folder.rglob("*") if p.is_symlink()]
    if links:
        return [f"symlink not allowed: {p.relative_to(folder)}" for p in links], facts
    size = sum(p.stat().st_size for p in folder.rglob("*") if p.is_file()) / 2**20
    facts["folder_mb"] = round(size, 1)
    if size > MAX_FOLDER_MB:
        probs.append(f"folder is {size:.0f} MB (limit {MAX_FOLDER_MB})")
    has = [(folder / f).is_file() for f in DUEL_FILES]
    duel_logs = sorted(folder.glob("train_log_duel*.csv"))
    if require_duel and not (any(has) or duel_logs):
        probs.append("no Mine Duel entry (model_duel.json, weights_duel.pt, train_log_duel.csv)")
    if any(has) or duel_logs:
        for f, h in zip(DUEL_FILES, has):
            if not h:
                probs.append(f"duel entry: missing {f}")
        if not duel_logs:
            probs.append("duel entry: missing train_log_duel.csv")
        if code_required and not _has_duel_code(folder):
            probs.append("duel entry: missing duel_code (upload Mine_Duel.ipynb, the notebook that trained it)")
        dtot = dgames = 0
        for lg in duel_logs:
            pr, d, g = check_duel_log(lg)
            probs += pr
            dtot += d
            dgames += g
        facts["duel_decisions"], facts["duel_games"] = dtot, dgames
        if dtot > DUEL_BUDGET:
            probs.append(f"duel logs report {dtot:,} decisions (budget {DUEL_BUDGET:,})")
        if load_model and all(has):
            try:
                from .policy_net import load_submission     # needs torch: only for a Mine Duel entry
                dn = load_submission(str(folder / "model_duel.json"), str(folder / "weights_duel.pt"))
                if dn.game != "duel":
                    raise ValueError('model_duel.json needs "game": "duel"')
                facts["duel_net"] = dn
                facts["duel_params"] = sum(p.numel() for p in dn.parameters())
            except Exception as e:  # noqa: BLE001
                msg = str(e)
                if "weights_only" in msg or "Unsupported global" in msg:
                    msg = "weights_duel.pt holds a whole pickled network; save net.state_dict() instead"
                probs.append(f"duel model does not load: {msg}")
    return [p if len(p) <= 300 else p[:297] + "..." for p in probs], facts
