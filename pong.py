"""A tiny, fully deterministic 40x40 Pong used as the ground-truth game engine.

Everything the next frame depends on is visible in the last few frames, so a
world model can in principle predict it perfectly. That makes "how many frames
until the network drifts from the real game" a clean metric.

Actions (left paddle, the player): 0 = stay, 1 = up, 2 = down.
The right paddle is a deterministic AI that reacts late, so it can miss.
"""
from __future__ import annotations

import numpy as np

H = W = 40
PADDLE_H = 6
BALL = 2
OPP_REACT_X = 29
PADDLE_SPEED = 2          # paddles move 2 px per frame, the ball 1 px per axis
LEFT_X, RIGHT_X = 1, W - 2
N_ACTIONS = 3


class Pong:
    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.ly = H // 2 - PADDLE_H // 2
        self.ry = H // 2 - PADDLE_H // 2
        self.serve(direction=int(self.rng.choice([-1, 1])), dy=int(self.rng.choice([-1, 1])))
        self.score = [0, 0]
        return self.render()

    def serve(self, direction: int, dy: int):
        self.bx, self.by = W // 2 - 1, H // 2 - 1
        self.vx, self.vy = direction, dy

    def step(self, action: int):
        # player paddle
        if action == 1:
            self.ly = max(0, self.ly - PADDLE_SPEED)
        elif action == 2:
            self.ly = min(H - PADDLE_H, self.ly + PADDLE_SPEED)
        # opponent: reacts late (only once the ball is close), so it can be beaten
        if self.vx > 0 and self.bx > OPP_REACT_X:
            target = self.by + BALL // 2 - PADDLE_H // 2
            self.ry += int(np.clip(target - self.ry, -PADDLE_SPEED, PADDLE_SPEED))
            self.ry = int(np.clip(self.ry, 0, H - PADDLE_H))

        # ball
        nx, ny = self.bx + self.vx, self.by + self.vy
        if ny < 0 or ny > H - BALL:
            self.vy = -self.vy
            ny = self.by + self.vy
        # paddle collisions: the ball bounces only on the step it reaches a paddle's face.
        # Once it is level with the paddle column it is past it, and the point is lost.
        if self.vx < 0 and nx == LEFT_X + 1 and self._overlap(self.ly, ny):
            self.vx = 1
            nx = self.bx + self.vx
        elif self.vx > 0 and nx + BALL - 1 == RIGHT_X - 1 and self._overlap(self.ry, ny):
            self.vx = -1
            nx = self.bx + self.vx
        self.bx, self.by = nx, ny

        # scoring: ball fully past a paddle -> re-serve toward the side that conceded
        if self.bx < 0:
            self.score[1] += 1
            self.serve(direction=-1, dy=self.vy)
        elif self.bx > W - BALL:
            self.score[0] += 1
            self.serve(direction=1, dy=self.vy)
        return self.render()

    @staticmethod
    def _overlap(py: int, by: int) -> bool:
        return by + BALL - 1 >= py and by <= py + PADDLE_H - 1

    def render(self) -> np.ndarray:
        f = np.zeros((H, W), dtype=np.uint8)
        f[self.ly:self.ly + PADDLE_H, LEFT_X] = 1
        f[self.ry:self.ry + PADDLE_H, RIGHT_X] = 1
        bx0, by0 = max(self.bx, 0), max(self.by, 0)
        f[by0:self.by + BALL, bx0:self.bx + BALL] = 1
        return f


class NoisyTracker:
    """Self-play policy for data collection: mostly tracks the ball, sometimes
    holds a random key for a while, so we see hits, misses and idle movement."""

    def __init__(self, rng: np.random.Generator, skill: float = 0.7):
        self.rng, self.skill = rng, skill
        self.hold, self.held = 0, 0

    def __call__(self, g: Pong) -> int:
        if self.hold > 0:
            self.hold -= 1
            return self.held
        if self.rng.random() < self.skill:
            c = g.ly + PADDLE_H // 2
            t = g.by + 1
            return 0 if abs(c - t) <= 1 else (1 if t < c else 2)
        self.held = int(self.rng.integers(0, N_ACTIONS))
        self.hold = int(self.rng.integers(1, 6))
        return self.held


def objects(frame: np.ndarray) -> tuple[float, float, tuple[float, float] | None]:
    """Extract (left paddle center y, right paddle center y, ball centroid) from a frame."""
    f = frame > 0.5
    lp = np.nonzero(f[:, LEFT_X])[0]
    rp = np.nonzero(f[:, RIGHT_X])[0]
    mid = f.copy()
    mid[:, LEFT_X] = 0
    mid[:, RIGHT_X] = 0
    ys, xs = np.nonzero(mid)
    ball = (float(xs.mean()), float(ys.mean())) if len(xs) else None
    return (float(lp.mean()) if len(lp) else -1.0, float(rp.mean()) if len(rp) else -1.0, ball)
