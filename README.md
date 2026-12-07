# neural-pong: Neural Pong: An Interactive Neural World Model (Neural Game Engine)

**An action-conditioned neural network that replaces the game engine: a 2.4M-parameter U-Net generates every next frame of Pong from past frames and player input, with autoregressive rollouts running in real time in the browser.**

A 2.4M-parameter neural network that *is* a game of Pong. It draws each next frame from the last four frames and the key you press. After the first four frames, no game code runs.

**[Play it in your browser](https://rkparikh77.github.io/neural-pong/)**: the model runs client-side with ONNX Runtime Web, next to the real game on the same key presses.

![Real game, best model, and a weaker model driven by the same key presses](results/dream.gif)

Left: the real game. Middle (green): the network's dream of it, fed the same key presses. Right (red): a weaker training variant that drifts away.

The best model stays in step with the real game for all 2,900 frames (97 seconds at 30 fps) in 69 of 100 test games, and predicts a single next frame pixel-perfectly 99.98% of the time.

## Highlights

- **Long-horizon stability:** stays in sync with the real game for all 2,900 frames (97 s) in 69 of 100 unseen games; 99.98% of single next frames pixel-perfect.
- **Fighting autoregressive drift:** compares plain teacher forcing, noise augmentation and self-forcing training.
- **Interactive demo:** exported to ONNX and run client-side with ONNX Runtime Web, side by side with the real game.

## Results

Each model starts from 4 real frames of a game it has never seen, then runs on its own output for 2,900 frames while the recorded key presses are replayed. A rollout is "in sync" while both paddles and the ball, read back out of the dreamed pixels, are within 2 pixels of the real game. 100 independent test games.

| Training variant | Single next frame pixel-perfect | Games in sync for all 2,900 frames | Median frames in sync |
|---|---|---|---|
| Plain next-frame prediction (`teacher`) | 99.91% | 45 / 100 | 1,972 |
| **+ light input noise (`noise`)** | **99.98%** | **69 / 100** | **2,900 or more** |
| + self-forcing fine-tune (`selfforce`) | 99.71% | 39 / 100 | 1,740 |

![Fraction of rollouts still in sync over time](results/sync_curve.png)

- **One-step accuracy hides the real problem.** All three models are above 99.7% on single frames. Over 2,900 frames of feeding on their own output, they differ by a factor of almost two.
- **A little input noise helped a lot.** Flipping up to 0.3% of the context pixels during training (about 5 pixels per frame) took full-length rollouts from 45 to 69 out of 100. This is the trick the GameNGen paper uses: the model learns to clean up small mistakes instead of compounding them.
- **Too much noise is worse than none.** My first attempt flipped up to 2% of pixels, which is 32 pixels in a frame where the ball is 4. It did worse than the plain model.
- **Self-forcing did not help here.** Fine-tuning by unrolling the model on its own predictions for 6 steps and backpropagating through the rollout sounded like the principled fix. It scored below the model it started from. I report it because it is a real result, not because I can fully explain it; a longer unroll or a higher learning rate might change it.

## Where it still breaks

`diagnose.py` looks at what the real game was doing when each rollout fell out of sync. For the best model's 31 failures:

| What was happening | Failures |
|---|---|
| Ball at the left (player's) paddle | 12 |
| Serve right after a point | 12 |
| Ball at the right paddle | 6 |
| Open play | 1 |

Almost every failure is at a rare, discontinuous event: a hit-or-miss decision that comes down to one pixel, or the ball teleporting to the center after a point. Open play (the ball flying, bouncing off walls) is essentially solved. Points are only about 2% of training frames, so more data on those events is the obvious next step.

## How it works

- **The game** (`pong.py`): a deterministic 40x40 Pong. Paddles move 2 pixels per frame, the ball 1 pixel per axis. The opponent only reacts once the ball is close, so it can be beaten. Everything the next frame depends on is visible in the previous few frames, so a perfect model is possible in principle.
- **The data** (`data.py`): 200,000 frames of self-play by a noisy ball-tracking policy with randomly held keys, so the data includes hits, misses and idle movement.
- **The model** (`model.py`): a small U-Net. Input is the last 4 frames plus a learned embedding of the key (stay, up, down) broadcast over the image; output is the next frame.
- **The loss** (`train.py`): per-pixel cross-entropy, with pixels that are lit or that changed since the last frame weighted up. The ball is 4 pixels out of 1,600; without the weighting the model can score well by never drawing it.
- **Frames are binarized** at 0.5 before being fed back in. That acts as error correction on every step: a slightly-off pixel is snapped back to on or off instead of accumulating.

One thing I got wrong first: my original collision rule let a paddle "save" a ball that had already passed it. That made some frames ambiguous (the same pixels could lead to two different futures), and the model failed exactly there. Fixing the game rule fixed those failures. If a world model keeps failing at one event, check whether the event is predictable from what the model can see.

## Run it

```bash
pip install -r requirements.txt

python play.py                    # play inside the network: W/S or arrow keys, R to reset, Q to quit
```

The browser demo is in `web/`. `python export_onnx.py` converts the checkpoint to ONNX (9.6 MB) and checks it frame by frame against PyTorch (0 of 497 test frames differ). Serve it with `python -m http.server --directory web`. In the browser the model takes about 20 ms per frame on WebAssembly.

A trained checkpoint (`ckpt/noise.pt`) is included, and the model runs at about 5 ms per frame on a laptop CPU. To reproduce everything:

```bash
python data.py --frames 200000                                           # training games
python data.py --frames 300000 --ep_len 3000 --seed 123 --out data/test.npz   # 100 long test games
sh train_all.sh                                                          # three variants, ~30 min on an M-series Mac
python evaluate.py                                                       # table, curve and GIF
python diagnose.py ckpt/noise.pt
```

## Caveats

- One training seed per variant. The gap between 45 and 69 out of 100 is large, but I have not measured how much it moves from seed to seed.
- The three variants do not have equal compute: self-forcing is the plain model plus 1,500 extra steps.
- "In sync" allows a 2-pixel tolerance. It measures whether the game state matches, not whether every pixel does.
- This Pong is deterministic and tiny. Games with randomness or hidden state need a different kind of model (GameNGen and DIAMOND use diffusion).

## Resume line

Trained a 2.4M-parameter convolutional world model that simulates Pong frame by frame from player input, staying consistent with the real game for 2,900+ frames (97 seconds) in 69% of unseen games.

## References

- [Diffusion Models Are Real-Time Game Engines](https://arxiv.org/abs/2408.14837) (GameNGen)
- [World Models](https://arxiv.org/abs/1803.10122), Ha and Schmidhuber
- [DIAMOND](https://github.com/eloialonso/diamond)

Project idea from Volkan's "5 ML Projects I'd Build If I Was Actually Cracked".
