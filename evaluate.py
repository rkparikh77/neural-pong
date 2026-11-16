"""Dream rollouts vs the real game, driven by the same key presses.

For every checkpoint: start from 4 real frames, then feed the model its own
frames for `--horizon` steps while replaying the recorded keys. The "sync
horizon" is the first frame where the dreamed game state (paddles + ball,
read back out of the pixels) no longer matches the real engine.

Writes results/metrics.json, results/sync_curve.png and results/dream.gif.
"""
import argparse
import json
import os
import numpy as np
import torch
from model import WorldModel, CTX, n_params
from pong import objects

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def rollout(m, frames, actions, horizon):
    """frames: (N, CTX+horizon, 40, 40) real; actions: (N, horizon). Returns dreamed (N, horizon, 40, 40)."""
    ctx = frames[:, :CTX].float()
    out = []
    for k in range(horizon):
        nxt = (torch.sigmoid(m(ctx, actions[:, k])) > 0.5).float()
        out.append(nxt)
        ctx = torch.cat([ctx[:, 1:], nxt[:, None]], 1)
    return torch.stack(out, 1)


def in_sync(real, dream):
    rl, rr, rb = objects(real)
    dl, dr, db = objects(dream)
    if db is None or rb is None:
        return db is None and rb is None
    return (abs(rl - dl) <= 1.5 and abs(rr - dr) <= 1.5
            and abs(rb[0] - db[0]) <= 2 and abs(rb[1] - db[1]) <= 2)


def sync_horizons(real, dream):
    """First step at which each rollout leaves sync (== horizon if it never does)."""
    N, Hn = dream.shape[:2]
    hz = np.full(N, Hn)
    for i in range(N):
        for k in range(Hn):
            if not in_sync(real[i, k], dream[i, k]):
                hz[i] = k
                break
    return hz


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", default=["ckpt/teacher.pt", "ckpt/noise.pt", "ckpt/selfforce.pt"])
    ap.add_argument("--data", default="data/test.npz")
    ap.add_argument("--horizon", type=int, default=2900)
    ap.add_argument("--starts", type=int, default=1, help="rollouts per test game")
    a = ap.parse_args()
    os.makedirs("results", exist_ok=True)

    d = np.load(a.data)
    F_, A_ = d["frames"], d["actions"].astype(np.int64)
    rng = np.random.default_rng(0)
    fr, ac = [], []
    for e in range(F_.shape[0]):
        for s in rng.integers(0, F_.shape[1] - CTX - a.horizon, a.starts):
            fr.append(F_[e, s:s + CTX + a.horizon])
            ac.append(A_[e, s + CTX - 1:s + CTX - 1 + a.horizon])
    fr, ac = np.stack(fr), np.stack(ac)
    real = fr[:, CTX:]

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    metrics, dreams = {}, {}
    for path in a.ckpts:
        if not os.path.exists(path):
            continue
        name = os.path.basename(path).replace(".pt", "")
        m = WorldModel().to(dev).eval()
        m.load_state_dict(torch.load(path, map_location=dev))
        dream = rollout(m, torch.from_numpy(fr).to(dev), torch.from_numpy(ac).to(dev), a.horizon).cpu().numpy()
        hz = sync_horizons(real, dream)
        # 1-step accuracy: fraction of single next-frame predictions that are pixel-perfect
        with torch.no_grad():
            T = 200
            ctxs = torch.from_numpy(np.stack([fr[:, t:t + CTX] for t in range(T)], 1)).to(dev).float().flatten(0, 1)
            acts = torch.from_numpy(ac[:, :T]).to(dev).flatten()
            pred = torch.cat([(torch.sigmoid(m(c, x)) > 0.5) for c, x in zip(ctxs.split(512), acts.split(512))]).cpu().numpy()
            exact = (pred == real[:, :T].reshape(-1, 40, 40).astype(bool)).all((1, 2)).mean()
        metrics[name] = {
            "params_M": round(n_params(m) / 1e6, 2),
            "one_step_pixel_perfect": round(float(exact), 4),
            "sync_median": float(np.median(hz)),
            "sync_mean": round(float(hz.mean()), 1),
            "sync_min": int(hz.min()),
            "frac_full_horizon": round(float((hz == a.horizon).mean()), 3),
            "n_rollouts": int(len(hz)), "horizon": a.horizon,
        }
        dreams[name] = (dream, hz)
        ks = np.arange(a.horizon + 1)
        ax.plot(ks, [(hz >= k).mean() for k in ks], label=f"{name} (median {int(np.median(hz))})", lw=2)
        print(name, metrics[name])
    ax.set_xlabel("frames since the model took over")
    ax.set_ylabel("fraction of rollouts still in sync")
    ax.set_title("How long does the dreamed Pong match the real one?")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig("results/sync_curve.png", dpi=150)
    json.dump(metrics, open("results/metrics.json", "w"), indent=2)

    # GIF: real | dream (best model) | dream (worst model), same keys
    import imageio.v2 as imageio
    order = sorted(dreams, key=lambda n: metrics[n]["sync_mean"])
    worst, best = order[0], order[-1]
    i = int(np.argmin(dreams[worst][1]))                       # rollout where the weak model breaks earliest
    n = min(a.horizon, 400)
    S = 5

    def up(x, tint):
        img = np.kron(x, np.ones((S, S)))[..., None] * np.array(tint)[None, None]
        return np.pad(img, ((4, 4), (4, 4), (0, 0)), constant_values=40).astype(np.uint8)

    gif = []
    for k in range(0, n):
        panels = [up(real[i, k], (255, 255, 255)), up(dreams[best][0][i, k], (120, 255, 160))]
        if worst != best:
            panels.append(up(dreams[worst][0][i, k], (255, 140, 120)))
        gif.append(np.concatenate(panels, 1))
    imageio.mimsave("results/dream.gif", gif, duration=1 / 30, loop=0)
    print(f"gif: real | {best} | {worst}  (rollout {i})")


if __name__ == "__main__":
    main()
