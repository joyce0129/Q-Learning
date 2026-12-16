"""Read a submitted notebook without running it: the learner cell, MY_PROTOCOL and the answers.

The grader uses these functions on the .ipynb you upload, and the notebook's final check
uses them on the cells you have run, so both read your work the same way.
"""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path

MAX_NOTEBOOK_MB = 60
PLACEHOLDER = "Replace this line with your answer."
ANSWER_RE = re.compile(r"\*\*\s*Answer\s+(\d\s*\([a-e]\)|AI)\s*[.:]?\s*\*\*\s*[.:]?", re.I)
LEARNER_NAMES = ("choose_action", "update")
PRELUDE = "import math\nimport random\n\nimport numpy as np\n\n"   # what the learner cell may rely on


def load_notebook(path) -> dict:
    path = Path(path)
    if path.stat().st_size > MAX_NOTEBOOK_MB * 2**20:
        raise ValueError(f"{path.name} is larger than {MAX_NOTEBOOK_MB} MB")
    try:
        nb = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path.name} is not a Jupyter notebook ({e})") from None
    if not isinstance(nb, dict) or not isinstance(nb.get("cells"), list) \
            or not all(isinstance(c, dict) for c in nb["cells"]):
        raise ValueError(f"{path.name} is not a Jupyter notebook")
    return nb


def _src(cell) -> str:
    s = cell.get("source", "")
    return "".join(s) if isinstance(s, list) else str(s)


def code_cells(nb) -> list[str]:
    return [_src(c) for c in nb["cells"] if isinstance(c, dict) and c.get("cell_type") == "code"]


def _strip_magics(src: str):
    """IPython lines (%magic, !shell) are not Python: drop them and say so. A cell that starts with
    a cell magic (%%writefile, %%time ...) is not run as Python at all, so it is dropped whole."""
    if src.lstrip().startswith("%%"):
        first, _, body = src.lstrip().partition("\n")
        if first.split()[0] in ("%%time", "%%capture"):     # these run the cell's Python as usual
            src = body
        else:
            return "\n", 1                                  # %%writefile, %%bash ...: not Python that runs
    keep, dropped = [], 0
    for ln in src.splitlines():
        if ln.lstrip().startswith(("%", "!", "get_ipython().")):
            dropped += 1
            continue
        keep.append(ln)
    return "\n".join(keep) + "\n", dropped


def _parse(src):
    try:
        return ast.parse(src)
    except SyntaxError:
        return None


def _defines(tree) -> set[str]:
    return {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}


def extract_learner(sources: list[str]):
    """The code of the last cell(s) that define choose_action and update.
    Returns (source, notes); source is None if either function is missing."""
    last, notes = {}, []
    for k, raw in enumerate(sources):
        src, dropped = _strip_magics(raw)
        tree = _parse(src)
        if tree is None:
            if any(re.search(rf"^\s*def\s+{n}\s*\(", raw, re.M) for n in LEARNER_NAMES):
                last.update({n: (k, src, dropped, False) for n in LEARNER_NAMES
                             if re.search(rf"^\s*def\s+{n}\s*\(", raw, re.M)})
            continue
        for n in _defines(tree) & set(LEARNER_NAMES):
            last[n] = (k, src, dropped, True)
    missing = [n for n in LEARNER_NAMES if n not in last]
    if missing:
        return None, [f"no cell defines {' or '.join(missing)}"]
    cells = sorted({last[n][0]: last[n] for n in LEARNER_NAMES}.values())
    if len(cells) > 1:
        notes.append("choose_action and update are defined in different cells")
    if any(c[2] for c in cells):
        notes.append("the learner cell has %magic or !shell lines (ignored)")
    if not all(c[3] for c in cells):
        notes.append("the learner cell has a syntax error")
    return PRELUDE + "\n\n".join(c[1] for c in cells), notes


def extract_protocol(sources: list[str]):
    """MY_PROTOCOL from the last cell that assigns it, read as a literal (nothing is run).
    Returns (protocol or None, problems)."""
    found = None
    for raw in sources:
        src, _ = _strip_magics(raw)
        tree = _parse(src)
        if tree is None:
            if re.search(r"^MY_PROTOCOL\s*[:=]", raw, re.M):
                found = ("syntax", None)
            continue
        for node in tree.body:
            targets = node.targets if isinstance(node, ast.Assign) else (
                [node.target] if isinstance(node, ast.AnnAssign) and node.value is not None else [])
            if any(isinstance(t, ast.Name) and t.id == "MY_PROTOCOL" for t in targets):
                try:
                    found = ("ok", ast.literal_eval(node.value))
                except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                    found = ("not literal", None)
    if found is None:
        return None, ["no cell sets MY_PROTOCOL"]
    if found[0] == "syntax":
        return None, ["the MY_PROTOCOL cell has a syntax error"]
    if found[0] == "not literal":
        return None, ["MY_PROTOCOL must be typed out with { } and plain values, as in the example: "
                      "no dict(...), no variable names, no arithmetic (write 0.1, not 1/10)"]
    if not isinstance(found[1], dict):
        return None, ["MY_PROTOCOL must be a dictionary { ... }"]
    try:
        json.dumps(found[1])
    except (TypeError, ValueError):
        return None, ["MY_PROTOCOL holds something that is not a number, text or list (a set { } inside it?)"]
    return found[1], []


def _is_empty(body: str) -> bool:
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S).replace(PLACEHOLDER, "")
    return not re.sub(r"[\W_]+", "", body)


def unanswered(nb):
    """(questions whose answer is empty or still the placeholder, questions whose answer label was found).
    A cell may hold several answers, each starting at its bold label."""
    seen, empty = set(), []
    for c in nb["cells"]:
        if c.get("cell_type") != "markdown":
            continue
        s = _src(c)
        hits = list(ANSWER_RE.finditer(s))
        for i, m in enumerate(hits):
            q = re.sub(r"\s+", "", m.group(1)).lower()
            q = "AI" if q == "ai" else q
            seen.add(q)
            body = s[m.end(): hits[i + 1].start() if i + 1 < len(hits) else len(s)]
            if _is_empty(body) and q not in empty:
                empty.append(q)
    return empty, seen


def _has_assign(text: str, name: str) -> bool:
    return re.search(rf"^{name}\s*[:=]", text, re.M) is not None


def is_parts12(nb) -> bool:
    """True for the Parts 1-2 notebook: its metadata says so or, if a tool dropped the metadata,
    it assigns MY_PROTOCOL or defines choose_action."""
    kind = (nb.get("metadata") or {}).get("rl_minesweeper")
    if kind:
        return kind == "parts12"
    text = "\n".join(code_cells(nb))
    return _has_assign(text, "MY_PROTOCOL") or re.search(r"^def\s+choose_action\s*\(", text, re.M) is not None


def is_duel(nb) -> bool:
    kind = (nb.get("metadata") or {}).get("rl_minesweeper")
    if kind:
        return kind == "duel"
    return "DuelTrainingEnv" in "\n".join(code_cells(nb))
