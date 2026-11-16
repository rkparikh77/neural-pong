"""Generate self-play Pong trajectories: frames[t], actions[t] -> frames[t+1]."""
import argparse
import numpy as np
from pong import Pong, NoisyTracker


def generate(n_frames: int, ep_len: int, seed: int):
    rng = np.random.default_rng(seed)
    n_eps = n_frames // ep_len
    frames = np.zeros((n_eps, ep_len + 1, 40, 40), dtype=np.uint8)
    actions = np.zeros((n_eps, ep_len), dtype=np.uint8)
    for e in range(n_eps):
        g = Pong(seed=int(rng.integers(1 << 31)))
        # randomize starting paddle positions so all heights are covered
        g.ly, g.ry = int(rng.integers(0, 35)), int(rng.integers(0, 35))
        pol = NoisyTracker(rng, skill=float(rng.uniform(0.75, 0.99)))
        frames[e, 0] = g.render()
        for t in range(ep_len):
            a = pol(g)
            actions[e, t] = a
            frames[e, t + 1] = g.step(a)
    return frames, actions


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--frames", type=int, default=200_000)
    p.add_argument("--ep_len", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="data/train.npz")
    a = p.parse_args()
    import os
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    f, act = generate(a.frames, a.ep_len, a.seed)
    np.savez_compressed(a.out, frames=f, actions=act)
    print(f"saved {f.shape[0]} episodes x {act.shape[1]} steps -> {a.out}")
