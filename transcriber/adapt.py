"""A small head that turns per-frame feature blocks into a lead pitch track (plan.md § Adaptation).

    fit(items, residual)  -> Head trained on items = [{"blocks": [arrays], "hz": target, "mask": bool}]
    predict(head, blocks) -> Track on the 10 ms grid

Residual head (`residual=True`): the first block must be a track block (features.track_block, e.g.
Melodia's). Its pitch becomes a fixed prior on the output -- log-probabilities added to the head's
scores -- and the head's last layer starts at zero, so an untrained head reproduces that track and
training only learns corrections.

Targets per frame: `hz` > 0 = the lead's pitch, 0 = silent; `mask` False = no label (ignored).
Loss: cross-entropy against a soft label -- a Gaussian over the 20-cent pitch bins around the
target pitch, or the extra "silent" class. Nothing here knows about raags or notation.

Against memorising the few training recordings (2026-10-07: 0.945 on training folds, 0.578 held
out): `snapshots` returns copies at several step counts, for early stopping chosen on held-out
recordings by the caller; `shift` transposes each crop -- inputs and labels together -- by a
random whole number of semitones (`shift` = bins per semitone of each block along its pitch
axis, or None for blocks that cannot be transposed, which turns augmentation off).
"""

import copy

import numpy as np
import torch
from torch import nn

from . import config as C
from .contract import Track
from .features import bins_hz

A = C.ADAPT


class Head(nn.Module):
    """Project each block to `width`, sum, then dilated 1-D convolutions with residuals."""

    def __init__(self, dims, residual=False, width=None, layers=None):
        super().__init__()
        self.residual = residual
        w = width or A["width"]
        self.proj = nn.ModuleList(nn.Linear(d, w) for d in dims)
        self.convs = nn.ModuleList(
            nn.Conv1d(w, w, A["kernel"], padding=2 ** i * (A["kernel"] // 2), dilation=2 ** i)
            for i in range(layers or A["layers"]))
        self.out = nn.Linear(w, A["n_bins"] + 1)        # last class = silent
        if residual:
            nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, blocks):                           # blocks: list of (B, T, d)
        h = sum(p(b) for p, b in zip(self.proj, blocks)).transpose(1, 2)
        for c in self.convs:
            h = h + torch.nn.functional.gelu(c(h))
        out = self.out(h.transpose(1, 2))                # (B, T, n_bins + 1)
        return out + prior_logits(blocks[0]) if self.residual else out


def prior_logits(track):
    """Log-probabilities from a track block (bump over pitch bins, confidence, voiced flag):
    voiced -> 1 - eps on its bump, unvoiced -> 1 - eps on silent; eps spread evenly."""
    eps, k = A["prior_eps"], A["n_bins"] + 1
    bump, voiced = track[..., :A["n_bins"]], track[..., -1:]
    pitch = bump / bump.sum(-1, keepdim=True).clamp(min=1e-9)
    p = torch.cat([voiced * pitch, 1 - voiced], -1) * (1 - eps) + eps / k
    return torch.log(p)


def soft_labels(hz):
    """(T, n_bins + 1) target distributions; zeros for 0 Hz are replaced by the silent class."""
    y = np.zeros((len(hz), A["n_bins"] + 1), np.float32)
    v = hz > 0
    b = 1200 * np.log2(hz[v] / A["fmin_hz"]) / A["cents_per_bin"]
    g = np.exp(-0.5 * ((np.arange(A["n_bins"])[None] - b[:, None]) / A["label_sigma_bins"]) ** 2)
    y[v, :-1] = g / g.sum(1, keepdims=True)
    y[~v, -1] = 1.0
    return y


def _roll(x, k, width):
    """Shift the first `width` columns of x (T, d) by k along the pitch axis, zero-filled."""
    if k == 0:
        return x
    out = x.copy()
    out[:, :width] = 0
    if k > 0:
        out[:, k:width] = x[:, :width - k]
    else:
        out[:, :width + k] = x[:, -k:width]
    return out


def _crops(items, rng, shift=None):
    """One batch of random `crop`-frame windows (items shorter than a crop are zero-padded),
    each transposed by a random number of semitones when `shift` allows it."""
    xs, ys, ms = [], [], []
    bins_semi = round(100 / A["cents_per_bin"])
    for it in rng.choice(items, A["batch"]):
        n, L = len(it["hz"]), A["crop"]
        a = int(rng.integers(0, max(1, n - L)))
        pad = lambda x: np.pad(x[a:a + L], [(0, L - len(x[a:a + L]))] + [(0, 0)] * (x.ndim - 1))
        bl, y = [pad(b) for b in it["blocks"]], pad(it["y"])
        if shift and None not in shift:
            k = int(rng.integers(-A["shift_semitones"], A["shift_semitones"] + 1))
            bl = [_roll(b, k * s, A["n_bins"] if s == bins_semi else b.shape[1]) for b, s in zip(bl, shift)]
            y = np.concatenate([_roll(y[:, :-1], k * bins_semi, A["n_bins"]), y[:, -1:]], 1)
        xs.append(bl); ys.append(y); ms.append(pad(it["mask"]))
    t = lambda x: torch.from_numpy(np.stack(x)).to(C.DEVICE)
    return [t([x[i] for x in xs]) for i in range(len(xs[0]))], t(ys), t(ms)


def fit(items, residual=False, log=None, steps=None, snapshots=(), shift=None, init=None, size=None):
    """The trained head (CPU), or {step: head} for the steps in `snapshots`. `init`: a trained head
    to continue from (fine-tuning, at `finetune_lr`); step 0 then means `init` unchanged."""
    torch.manual_seed(A["seed"])
    rng = np.random.default_rng(A["seed"])
    items = [dict(it, y=soft_labels(it["hz"])) for it in items]
    head = (copy.deepcopy(init) if init is not None
            else Head([b.shape[1] for b in items[0]["blocks"]], residual, **(size or {}))).to(C.DEVICE).train()
    opt = torch.optim.Adam(head.parameters(), lr=A["finetune_lr"] if init is not None else A["lr"])
    steps = max(snapshots) if snapshots else (A["steps"] if steps is None else steps)
    snaps = {0: copy.deepcopy(head).cpu().eval()} if init is not None and 0 in snapshots else {}
    for step in range(1, steps + 1):
        x, y, m = _crops(items, rng, shift)
        logp = torch.log_softmax(head(x), -1)
        loss = -((logp * y).sum(-1) * m).sum() / m.sum().clamp(min=1)
        opt.zero_grad(); loss.backward(); opt.step()
        if log and step % 500 == 0:
            log(f"    step {step}: loss {loss.item():.3f}")
        if step in snapshots:
            snaps[step] = copy.deepcopy(head).cpu().eval()
    return snaps if snapshots else head.cpu().eval()


def predict(head, blocks):
    with torch.no_grad():
        p = torch.softmax(head([torch.from_numpy(b)[None] for b in blocks]), -1)[0].numpy()  # CPU
    voiced = p[:, -1] < 1 - A["voiced_threshold"]
    k = p[:, :-1].argmax(1)
    lo, hi = np.maximum(k - 2, 0), np.minimum(k + 3, A["n_bins"])
    hz = bins_hz()
    est = np.array([np.exp(np.average(np.log(hz[a:b]), weights=p[t, a:b] + 1e-9))
                    for t, (a, b) in enumerate(zip(lo, hi))])
    return Track(np.where(voiced, est, 0.0).astype(np.float32), A["hop_s"], 1 - p[:, -1])
