from __future__ import annotations

import math
import numpy as np

from .env import neighbours


def posterior(obs: np.ndarray, n_mines: int, max_nodes: int = 2_000_000, return_total: bool = False):
    h, w = obs.shape
    n = h * w
    flat = obs.reshape(-1)
    nb = neighbours(h, w)
    unknown = flat == -1
    known_mine = flat == -2
    n_mines = n_mines - int(known_mine.sum())
    cons = {}
    for i in range(n):
        if flat[i] < 0:
            continue
        cells = tuple(int(x) for x in nb[i] if unknown[x])
        need = int(flat[i]) - int(known_mine[nb[i]].sum())
        if need < 0 or need > len(cells):
            raise RuntimeError("inconsistent observation")
        if cells:
            cons[cells] = need
    cons = [(list(k), v) for k, v in cons.items()]

    frontier = sorted({c for cells, _ in cons for c in cells})
    fidx = {c: k for k, c in enumerate(frontier)}
    parent = list(range(len(frontier)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for cells, _ in cons:
        r0 = find(fidx[cells[0]])
        for c in cells[1:]:
            parent[find(fidx[c])] = r0
    comps = {}
    for cells, need in cons:
        comps.setdefault(find(fidx[cells[0]]), []).append((cells, need))

    M = n_mines
    nodes = [0]
    comp_list = []
    for ccons in comps.values():
        # order cells so constraints close early: walk the frontier cell to
        # neighbouring cell through shared constraints (BFS), not by index
        cset = {c for cs, _ in ccons for c in cs}
        adj = {c: set() for c in cset}
        for cs, _ in ccons:
            for c in cs:
                adj[c].update(cs)
        cells, seen_c, queue = [], set(), [min(cset)]
        while queue:
            c = queue.pop(0)
            if c in seen_c:
                continue
            seen_c.add(c)
            cells.append(c)
            queue.extend(sorted(adj[c] - seen_c))
        loc = {c: k for k, c in enumerate(cells)}
        m = len(cells)
        cell_cons = [[] for _ in range(m)]
        need = []
        size = []
        for q, (cs, nd) in enumerate(ccons):
            need.append(nd)
            size.append(len(cs))
            for c in cs:
                cell_cons[loc[c]].append(q)
        ways = [0] * (m + 1)
        cell_ways = [[0] * (m + 1) for _ in range(m)]
        assign = [0] * m
        rem_need = need[:]
        rem_un = size[:]
        aborted = [False]

        def rec(pos, kk):
            if aborted[0]:
                return
            nodes[0] += 1
            if nodes[0] > max_nodes:
                aborted[0] = True
                return
            if pos == m:
                ways[kk] += 1
                for z in range(m):
                    if assign[z]:
                        cell_ways[z][kk] += 1
                return
            cc = cell_cons[pos]
            for v in (0, 1):
                if v and kk + 1 > M:
                    continue
                ok = True
                for q in cc:
                    rem_un[q] -= 1
                    rem_need[q] -= v
                    if rem_need[q] < 0 or rem_need[q] > rem_un[q]:
                        ok = False
                if ok:
                    assign[pos] = v
                    rec(pos + 1, kk + v)
                for q in cc:
                    rem_un[q] += 1
                    rem_need[q] += v
                assign[pos] = 0

        rec(0, 0)
        if aborted[0]:
            raise RuntimeError("enumeration budget exceeded")
        comp_list.append((cells, ways, cell_ways))

    n_unknown = int(unknown.sum())
    n_interior = n_unknown - len(frontier)

    def conv(a, b):
        out = [0] * (len(a) + len(b) - 1)
        for p, x in enumerate(a):
            if x:
                for q, y in enumerate(b):
                    if y:
                        out[p + q] += x * y
        return out

    def binom(nn, k):
        return math.comb(nn, k) if 0 <= k <= nn else 0

    full = [1]
    for _, ways, _ in comp_list:
        full = conv(full, ways)
    total = sum(full[k] * binom(n_interior, M - k) for k in range(len(full)))
    p = np.full(n, np.nan)
    if total == 0:
        raise RuntimeError("inconsistent observation")
    for ci, (cells, ways, cell_ways) in enumerate(comp_list):
        others = [1]
        for oj, (_, w2, _) in enumerate(comp_list):
            if oj != ci:
                others = conv(others, w2)
        m = len(cells)
        tail = [sum(others[j] * binom(n_interior, M - k - j) for j in range(len(others)))
                for k in range(m + 1)]
        for j, g in enumerate(cells):
            p[g] = sum(cell_ways[j][k] * tail[k] for k in range(m + 1)) / total
    if n_interior > 0:
        num = sum(full[k] * binom(n_interior - 1, M - k - 1) for k in range(len(full)))
        pi = num / total
        for i in range(n):
            if unknown[i] and i not in fidx:
                p[i] = pi
    if return_total:
        return p, total
    return p
