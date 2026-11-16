"""Play Pong inside the network. No game code runs after the first 4 frames.

    python play.py                 # W / S or Up / Down to move, R to reset, Q to quit
    python play.py --ckpt ckpt/teacher.pt   # feel how a weaker model falls apart
"""
import argparse
import tkinter as tk
import numpy as np
import torch
from model import WorldModel, CTX
from pong import Pong

S = 12


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/noise.pt")
    ap.add_argument("--fps", type=int, default=30)
    a = ap.parse_args()
    m = WorldModel().eval()
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))

    def seed_ctx():
        g = Pong(seed=np.random.randint(1 << 30))
        fs = [g.render()] + [g.step(0) for _ in range(CTX - 1)]
        return torch.from_numpy(np.stack(fs)).float()[None]

    state = {"ctx": seed_ctx(), "key": 0}
    root = tk.Tk()
    root.title("Pong, dreamed by a neural network")
    canvas = tk.Canvas(root, width=40 * S, height=40 * S, bg="black", highlightthickness=0)
    canvas.pack()
    keys = {"w": 1, "Up": 1, "s": 2, "Down": 2}
    root.bind("<KeyPress>", lambda e: state.update(key=keys.get(e.keysym, state["key"])))
    root.bind("<KeyRelease>", lambda e: state.update(key=0) if e.keysym in keys else None)
    root.bind("r", lambda e: state.update(ctx=seed_ctx()))
    root.bind("q", lambda e: root.destroy())

    def tick():
        with torch.no_grad():
            nxt = (torch.sigmoid(m(state["ctx"], torch.tensor([state["key"]]))) > 0.5).float()
        state["ctx"] = torch.cat([state["ctx"][:, 1:], nxt[:, None]], 1)
        canvas.delete("all")
        for y, x in zip(*np.nonzero(nxt[0].numpy())):
            canvas.create_rectangle(x * S, y * S, (x + 1) * S, (y + 1) * S, fill="#7CFFA0", width=0)
        root.after(1000 // a.fps, tick)

    tick()
    root.mainloop()


if __name__ == "__main__":
    main()
