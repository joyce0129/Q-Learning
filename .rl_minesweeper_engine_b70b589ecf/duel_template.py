import argparse
import json
from pathlib import Path

import numpy as np
import torch

from minesweeper_rl.policy_net import build_policy, encode_duel
from minesweeper_rl.training import BudgetExhausted, DuelTrainingEnv, decisions_used, start_run

SPEC = {"game": "duel", "layers": [
    {"type": "conv", "out": 32, "k": 3}, {"type": "relu"},
    {"type": "conv", "out": 32, "k": 3}, {"type": "relu"},
    {"type": "conv", "out": 2, "k": 1}]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="my_submission")
    ap.add_argument("--decisions", type=int, default=50_000, help="stop after this many (budget is 2,000,000)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    net = build_policy(SPEC)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    start_run(str(out / "train_log_duel.csv"), game="duel")
    env = DuelTrainingEnv(seed=args.seed)          # self-play: one network plays both sides
    obs, info = env.reset()
    games = 0
    try:
        while decisions_used() < args.decisions:
            x = torch.from_numpy(encode_duel(obs)).unsqueeze(0)
            logits = net(x)[0]                     # illegal actions are already -inf
            dist = torch.distributions.Categorical(logits=logits)
            a = dist.sample()
            obs, gain, done, info = env.step(int(a))
            # TODO: the weakest possible learner (one-step REINFORCE on the mover's points).
            loss = -gain * dist.log_prob(a)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if done:
                obs, info = env.reset()
                games += 1
                if games % 2000 == 0:
                    print(f"decisions {decisions_used():>9,}  games {games:>6}", flush=True)
    except BudgetExhausted:
        print("training budget used up")
    torch.save(net.state_dict(), out / "weights_duel.pt")
    (out / "model_duel.json").write_text(json.dumps(SPEC, indent=1))
    print(f"saved {out}/model_duel.json and weights_duel.pt; now run: .venv/bin/python duel_arena.py {out}")


if __name__ == "__main__":
    main()
