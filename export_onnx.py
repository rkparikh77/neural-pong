"""Export the world model to ONNX for the browser demo, and check it against PyTorch.

    python export_onnx.py                 # ckpt/noise.pt -> web/pong.onnx

The exported graph takes the last 4 frames and the key, and returns the next
frame already thresholded to 0/1, so the page only has to feed it back in.
"""
import argparse
import os

import numpy as np
import torch

from model import CTX, WorldModel


class Step(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ctx, action):
        return (self.m(ctx, action) > 0).float()        # logit > 0  <=>  probability > 0.5


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/noise.pt")
    ap.add_argument("--out", default="web/pong.onnx")
    a = ap.parse_args()
    m = WorldModel().eval()
    m.load_state_dict(torch.load(a.ckpt, map_location="cpu"))
    step = Step(m).eval()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    ctx, act = torch.zeros(1, CTX, 40, 40), torch.zeros(1, dtype=torch.long)
    torch.onnx.export(step, (ctx, act), a.out, input_names=["ctx", "action"], output_names=["frame"],
                      opset_version=17, dynamo=False)

    import onnxruntime as ort
    sess = ort.InferenceSession(a.out, providers=["CPUExecutionProvider"])
    d = np.load("data/test.npz")
    frames, actions = d["frames"][0], d["actions"][0].astype(np.int64)
    mismatched = 0
    for t in range(CTX - 1, 500):
        c = frames[t - CTX + 1:t + 1][None].astype(np.float32)
        ref = step(torch.from_numpy(c), torch.from_numpy(actions[t:t + 1])).numpy()
        out = sess.run(None, {"ctx": c, "action": actions[t:t + 1]})[0]
        mismatched += int((ref != out).any())
    print(f"{a.out}: {os.path.getsize(a.out)/1e6:.1f} MB, frames differing from PyTorch: {mismatched}/497")
