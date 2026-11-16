"""Small conditional U-Net world model: (last 4 frames, key) -> next frame logits."""
import torch
import torch.nn as nn
import torch.nn.functional as F

CTX = 4
N_ACTIONS = 3


def block(cin, cout, dil=1):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, padding=dil, dilation=dil), nn.GroupNorm(8, cout), nn.SiLU(),
        nn.Conv2d(cout, cout, 3, padding=1), nn.GroupNorm(8, cout), nn.SiLU(),
    )


class WorldModel(nn.Module):
    def __init__(self, ch: int = 48):
        super().__init__()
        self.act_emb = nn.Embedding(N_ACTIONS, 16)
        self.inp = block(CTX + 16, ch)                      # 40x40
        self.d1 = block(ch, ch * 2)                          # 20x20
        self.d2 = block(ch * 2, ch * 4)                      # 10x10
        self.mid = nn.Sequential(block(ch * 4, ch * 4, 2), block(ch * 4, ch * 4, 4))
        self.u2 = block(ch * 4 + ch * 2, ch * 2)
        self.u1 = block(ch * 2 + ch, ch)
        self.out = nn.Conv2d(ch, 1, 1)

    def forward(self, ctx: torch.Tensor, action: torch.Tensor) -> torch.Tensor:
        """ctx: (B, 4, 40, 40) in [0,1]; action: (B,) long. Returns logits (B, 40, 40)."""
        B, _, H, W = ctx.shape
        a = self.act_emb(action)[:, :, None, None].expand(B, -1, H, W)
        x0 = self.inp(torch.cat([ctx, a], 1))
        x1 = self.d1(F.avg_pool2d(x0, 2))
        x2 = self.d2(F.avg_pool2d(x1, 2))
        x2 = self.mid(x2)
        y1 = self.u2(torch.cat([F.interpolate(x2, scale_factor=2), x1], 1))
        y0 = self.u1(torch.cat([F.interpolate(y1, scale_factor=2), x0], 1))
        return self.out(y0)[:, 0]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
