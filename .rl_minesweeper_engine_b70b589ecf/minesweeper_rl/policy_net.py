from __future__ import annotations

import json

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_PARAMS = 1_000_000
MAX_LAYERS = 40
MAX_WIDTH = 512          # channels out of any layer (after globalpool: 3x the input)
MAX_WEIGHTS_BYTES = 20 * 2**20
ALLOWED = {"conv", "res", "relu", "gelu", "tanh", "sigmoid", "groupnorm", "globalpool"}


# ------------------------------------------------------------------ encoding
DUEL_CHANNELS = 16


def encode_duel(obs: dict) -> np.ndarray:
    b = np.asarray(obs["board"])
    h, w = b.shape
    x = np.zeros((DUEL_CHANNELS, h, w), dtype=np.float32)
    unk = b == -1
    x[0] = unk
    for v in range(9):
        x[1 + v] = b == v
    x[10] = obs["mines_left"] / max(int(unk.sum()), 1)
    x[11] = 1.0
    x[12] = b == -2
    x[13] = b == -3
    mine, opp = obs["score"]
    x[14] = (mine - opp) / obs["n_mines"]
    x[15] = obs["mines_left"] / obs["n_mines"]
    return x


# --------------------------------------------------------------------- layers
class _Res(nn.Module):
    def __init__(self, ch, k, dilation):
        super().__init__()
        pad = dilation * (k // 2)
        self.c1 = nn.Conv2d(ch, ch, k, padding=pad, dilation=dilation)
        self.c2 = nn.Conv2d(ch, ch, k, padding=pad, dilation=dilation)

    def forward(self, x):
        return x + self.c2(F.relu(self.c1(F.relu(x))))


class _GlobalPool(nn.Module):

    def forward(self, x):
        h, w = x.shape[-2:]
        mean = x.mean(dim=(-2, -1), keepdim=True).expand(-1, -1, h, w)
        mx = x.amax(dim=(-2, -1), keepdim=True).expand(-1, -1, h, w)
        return torch.cat([x, mean, mx], dim=1)


def _preflight(layers, in_ch=None):
    ch, n = in_ch or DUEL_CHANNELS, 0
    for i, L in enumerate(layers):
        if not isinstance(L, dict):
            raise ValueError(f"layer {i}: must be an object")
        t = L.get("type")
        k = L.get("k", 3)
        if t in ("conv", "res") and (not isinstance(k, int) or k % 2 == 0 or not 1 <= k <= 7):
            raise ValueError(f"layer {i}: k must be an odd integer 1..7")
        if t == "conv":
            out = L.get("out")
            if not isinstance(out, int) or not 1 <= out <= MAX_WIDTH:
                raise ValueError(f"layer {i}: 'out' must be an integer 1..{MAX_WIDTH}")
            n += ch * out * k * k + out
            ch = out
        elif t == "res":
            n += 2 * (ch * ch * k * k + ch)
        elif t == "groupnorm":
            g = L.get("groups", 1)
            if not isinstance(g, int) or g < 1 or ch % g:
                raise ValueError(f"layer {i}: groups must be a positive integer dividing {ch}")
            n += 2 * ch
        elif t == "globalpool":
            ch *= 3
        if ch > MAX_WIDTH:
            raise ValueError(f"layer {i}: {ch} channels exceeds {MAX_WIDTH}")
        if n > MAX_PARAMS:
            raise ValueError(f"more than {MAX_PARAMS:,} parameters by layer {i}")


class PolicyNet(nn.Module):
    def __init__(self, spec: dict):
        super().__init__()
        self.game = spec.get("game")
        if self.game != "duel":
            raise ValueError('model_duel.json needs "game": "duel"')
        in_ch, out_ch = DUEL_CHANNELS, 2
        layers = spec.get("layers")
        if not isinstance(layers, list) or not layers:
            raise ValueError("spec needs a non-empty 'layers' list")
        if len(layers) > MAX_LAYERS:
            raise ValueError(f"at most {MAX_LAYERS} layers")
        _preflight(layers, in_ch)
        mods, ch = [], in_ch
        for i, L in enumerate(layers):
            t = L.get("type")
            if t not in ALLOWED:
                raise ValueError(f"layer {i}: type {t!r} not allowed")
            if t == "conv":
                k, d = int(L.get("k", 3)), int(L.get("dilation", 1))
                if k % 2 == 0 or not 1 <= k <= 7 or not 1 <= d <= 4:
                    raise ValueError(f"layer {i}: k must be odd 1..7, dilation 1..4")
                out = int(L["out"])
                mods.append(nn.Conv2d(ch, out, k, padding=d * (k // 2), dilation=d))
                ch = out
            elif t == "res":
                k, d = int(L.get("k", 3)), int(L.get("dilation", 1))
                if k % 2 == 0 or not 1 <= k <= 7 or not 1 <= d <= 4:
                    raise ValueError(f"layer {i}: k must be odd 1..7, dilation 1..4")
                mods.append(_Res(ch, k, d))
            elif t == "groupnorm":
                g = int(L.get("groups", 1))
                if ch % g:
                    raise ValueError(f"layer {i}: {ch} channels not divisible by {g} groups")
                mods.append(nn.GroupNorm(g, ch))
            elif t == "globalpool":
                mods.append(_GlobalPool())
                ch *= 3
            else:
                mods.append({"relu": nn.ReLU, "gelu": nn.GELU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}[t]())
        if ch != out_ch:
            raise ValueError(f"the last layer must leave {out_ch} channel(s) of logits; it leaves {ch}")
        self.body = nn.Sequential(*mods)
        n_params = sum(p.numel() for p in self.parameters())
        if n_params > MAX_PARAMS:
            raise ValueError(f"{n_params} parameters > limit {MAX_PARAMS}")
        self.spec = spec

    def forward(self, x):
        logits = self.body(x).flatten(1)   # (B, 2*H*W) = REVEAL logits for every cell, then CLAIM logits
        unk = x[:, 0].flatten(1) > 0.5
        legal = torch.cat([unk | (x[:, 13].flatten(1) > 0.5), unk], dim=1)
        return logits.masked_fill(~legal, float("-inf"))


def build_policy(spec) -> PolicyNet:
    if isinstance(spec, str):
        with open(spec, encoding="utf-8") as f:
            spec = json.load(f)
    return PolicyNet(spec)


def load_submission(model_json: str, weights_pt: str) -> PolicyNet:
    import os
    if os.path.getsize(model_json) > 100_000:
        raise ValueError(f"{os.path.basename(model_json)} is too large")
    if os.path.getsize(weights_pt) > MAX_WEIGHTS_BYTES:
        raise ValueError(f"{os.path.basename(weights_pt)} exceeds {MAX_WEIGHTS_BYTES // 2**20} MB")
    import zipfile
    if not zipfile.is_zipfile(weights_pt):
        raise ValueError("weights file is not in torch.save's standard format (save net.state_dict() with torch.save)")
    with zipfile.ZipFile(weights_pt) as z:    # what torch.load would allocate, checked before it does
        unpacked = sum(i.file_size for i in z.infolist())
    if unpacked > MAX_WEIGHTS_BYTES:
        raise ValueError(f"weights file unpacks to {unpacked / 2**20:.0f} MB (limit {MAX_WEIGHTS_BYTES // 2**20} MB)")
    net = build_policy(model_json)
    state = torch.load(weights_pt, map_location="cpu", weights_only=True)
    net.load_state_dict(state, strict=True)
    bad = [k for k, v in net.state_dict().items() if v.is_floating_point() and not torch.isfinite(v).all()]
    if bad:
        raise ValueError(f"non-finite values in weights: {bad[:3]}")
    net.eval()
    return net


def as_duel_policy(net: PolicyNet):
    if net.game != "duel":
        raise ValueError("model_duel.json needs \"game\": \"duel\"")

    @torch.no_grad()
    def act(obs, legal):
        x = torch.from_numpy(encode_duel(obs)).unsqueeze(0)
        logits = net(x)[0]
        ok = torch.from_numpy(np.asarray(legal)) & torch.isfinite(logits)
        if not ok.any():
            return -1
        return int(logits.masked_fill(~ok, float("-inf")).argmax().item())
    return act
