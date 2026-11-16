"""Train the Pong world model.

Three training regimes, which is the point of the comparison:
  teacher   - classic next-frame prediction on real frames only
  noise     - same, but the context frames are corrupted (random pixel flips),
              so the model learns to clean up its own small mistakes (GameNGen trick)
  selfforce - start from `noise`, then fine-tune by unrolling the model on its OWN
              predictions for K steps and backpropagating through the whole rollout
              (straight-through binarization). Trains exactly the regime it's used in.
"""
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from model import WorldModel, CTX, n_params

dev = torch.device("mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu")


def loss_fn(logits, target, prev):
    # up-weight pixels that are lit or that changed: the ball is 4 of 1600 pixels
    w = 1.0 + 4.0 * target + 8.0 * (target != prev).float()
    return (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * w).mean()


def corrupt(ctx, p_max):
    if p_max <= 0:
        return ctx
    p = torch.rand(ctx.shape[0], 1, 1, 1, device=ctx.device) * p_max
    flip = (torch.rand_like(ctx) < p).float()
    return ctx * (1 - flip) + (1 - ctx) * flip


def hard(x):
    """Binarize in the forward pass, identity gradient in the backward pass."""
    return x + ((x > 0.5).float() - x).detach()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["teacher", "noise", "selfforce"], default="noise")
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--bs", type=int, default=128)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--noise", type=float, default=0.003)
    ap.add_argument("--unroll", type=int, default=8)
    ap.add_argument("--init", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--data", default="data/train.npz")
    a = ap.parse_args()
    torch.manual_seed(0)

    d = np.load(a.data)
    frames = torch.from_numpy(d["frames"]).to(dev)          # (E, T+1, 40, 40) uint8
    actions = torch.from_numpy(d["actions"].astype(np.int64)).to(dev)
    E, T1 = frames.shape[:2]

    m = WorldModel().to(dev)
    if a.init:
        m.load_state_dict(torch.load(a.init, map_location=dev))
    print(f"{a.mode}: {n_params(m)/1e6:.2f}M params, {E*(T1-1)} transitions, device={dev}")
    opt = torch.optim.AdamW(m.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.05)

    K = a.unroll if a.mode == "selfforce" else 1
    t0 = time.time()
    for step in range(a.steps):
        e = torch.randint(0, E, (a.bs,), device=dev)
        t = torch.randint(CTX - 1, T1 - 1 - K, (a.bs,), device=dev)
        idx = t[:, None] + torch.arange(-CTX + 1, K + 1, device=dev)[None]   # (B, CTX+K)
        seq = frames[e[:, None], idx].float()                                  # (B, CTX+K, 40, 40)
        act = actions[e[:, None], t[:, None] + torch.arange(K, device=dev)[None]]

        ctx = corrupt(seq[:, :CTX], a.noise if a.mode != "teacher" else 0.0)
        loss = 0.0
        for k in range(K):
            logits = m(ctx, act[:, k])
            target = seq[:, CTX + k]
            loss = loss + loss_fn(logits, target, seq[:, CTX + k - 1])
            if k + 1 < K:
                pred = hard(torch.sigmoid(logits))
                ctx = torch.cat([ctx[:, 1:], pred[:, None]], 1)
        loss = loss / K
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sched.step()
        if step % 500 == 0 or step == a.steps - 1:
            print(f"step {step:5d} loss {loss.item():.5f} ({time.time()-t0:.0f}s)", flush=True)
    torch.save(m.state_dict(), a.out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
