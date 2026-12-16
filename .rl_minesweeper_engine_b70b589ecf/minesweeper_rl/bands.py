from __future__ import annotations

HEADLINE_BANDS = [(0.62, 15), (0.55, 12), (0.45, 9), (0.35, 6), (0.0, 3)]   # Part 2(b) band: (lower edge, points of 15)

RULES_BAR = 5.0         # "beats the rules bot": mean margin above this (the unchanged template reaches about +3)
ORACLE_CLOSE = -5.0     # "close to the oracle bot": mean margin at or above this
BAND_MARKS = {"beats oracle bot": 15, "close to oracle bot": 12, "beats rules bot": 9,
              "below the rules bar": 5}

RANK_MARKS = [(90, 10), (80, 9), (70, 8), (60, 7), (50, 6), (40, 5), (30, 4)]   # (percentile floor, marks); else 3


def headline_marks(h: float) -> int:
    for edge, mk in HEADLINE_BANDS:
        if h >= edge:
            return mk
    return HEADLINE_BANDS[-1][1]


def duel_band(vs_rules: float, vs_oracle: float) -> str:
    if vs_oracle > 0:
        return "beats oracle bot"
    if vs_oracle >= ORACLE_CLOSE:
        return "close to oracle bot"
    if vs_rules > RULES_BAR:
        return "beats rules bot"
    return "below the rules bar"


def percentile(x: float, field: list[float]) -> float:
    if len(field) <= 1:
        return 100.0
    below = sum(o < x - 1e-9 for o in field)
    tied = sum(abs(o - x) <= 1e-9 for o in field) - 1
    return 100 * (below + 0.5 * tied) / (len(field) - 1)


def rank_marks(pct: float) -> int:
    for floor, mk in RANK_MARKS:
        if pct >= floor:
            return mk
    return 3
