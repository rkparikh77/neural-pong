"""What was happening in the real game at the moment a dream rollout fell out of sync?

    python diagnose.py ckpt/teacher.pt
"""
import sys
from collections import Counter

import numpy as np
import torch

from evaluate import CTX, WorldModel, dev, rollout, sync_horizons
from pong import LEFT_X, RIGHT_X, objects

H = 2900


def load_rollouts(path="data/test.npz", starts=1):
    d = np.load(path)
    F_, A_ = d["frames"], d["actions"].astype(np.int64)
    rng = np.random.default_rng(0)
    fr, ac = [], []
    for e in range(F_.shape[0]):
        for s in rng.integers(0, F_.shape[1] - CTX - H, starts):
            fr.append(F_[e, s:s + CTX + H])
            ac.append(A_[e, s + CTX - 1:s + CTX - 1 + H])
    return np.stack(fr), np.stack(ac)


def event(real, k):
    """Classify the real game around step k by what the ball was doing."""
    for j in range(k, max(k - 3, 0), -1):
        a, b = objects(real[j - 1])[2], objects(real[j])[2]
        if a is None or b is None:
            continue
        if abs(b[0] - a[0]) > 3:
            return "serve after a point"
        if a[0] <= LEFT_X + 3 or b[0] <= LEFT_X + 3:
            return "ball at the left paddle"
        if a[0] >= RIGHT_X - 4 or b[0] >= RIGHT_X - 4:
            return "ball at the right paddle"
        if min(a[1], b[1]) <= 1 or max(a[1], b[1]) >= 38:
            return "wall bounce"
    return "open play"


if __name__ == "__main__":
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "ckpt/teacher.pt"
    fr, ac = load_rollouts()
    real = fr[:, CTX:]
    m = WorldModel().to(dev).eval()
    m.load_state_dict(torch.load(ckpt, map_location=dev))
    dream = rollout(m, torch.from_numpy(fr).to(dev), torch.from_numpy(ac).to(dev), H).cpu().numpy()
    hz = sync_horizons(real, dream)
    broke = np.nonzero(hz < H)[0]
    c = Counter(event(real[i], hz[i]) for i in broke)
    print(f"{ckpt}: {len(broke)}/{len(hz)} rollouts left sync before frame {H}")
    for k, v in c.most_common():
        print(f"  {v:3d}  {k}")
