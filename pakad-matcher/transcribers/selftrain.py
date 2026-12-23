"""Self-training: teach ../transcriber's head to imitate Melodia on unlabelled audio, then let
probe.py fine-tune it on the notation (config prefix "pre:").

    poetry run python -m transcribers.selftrain           # small student -> probe/student_small.pt
    poetry run python -m transcribers.selftrain big       # big student   -> probe/student_big.pt

The head reads only the spectrogram (`cqt`) -- given Melodia as input it would just copy it.
Audio: the recordings that are neither notated nor used by any evaluation (validation or test
judgments, insight clips, wrong tonic): 60 recordings, 25 h; per student, a number of evenly
spaced excerpts of EXCERPT_S each (STUDENTS). Pseudo-labels per 10 ms frame, from Melodia: its pitch where it is voiced and
confident (salience at or above the median of its voiced frames), silent where it is unvoiced,
no label where it is voiced but unsure.
"""

import sys
from functools import lru_cache

import numpy as np
import torch

import audit
import config as C
import fullaudio
from insights import clips
from transcribers import probe, source  # noqa: F401  (source puts ../ on sys.path)
from transcriber import adapt, features  # noqa: E402

EXCERPT_S, EDGE = 30.0, 0.05                  # skip the first/last 5% of each recording
CONF_QUANTILE = 0.5
STUDENTS = {   # excerpts per recording, head size, steps
    "small": dict(excerpts=10, width=128, layers=4, steps=20000),    # 5 h of audio, 20 min
    "big": dict(excerpts=50, width=256, layers=6, steps=60000),      # all 25 h
}
OUT = C.TRANSCRIBERS_DIR / "probe" / "student_{}.pt"


def pool():
    notated = {audit.chunks()[c]["video"] for c in audit.notations()}
    evals = {j["video"] for sp in ("validation", "test", "unusable") for j in audit.splits()[sp]}
    evals |= {c["video"] for c in clips.registry(with_excluded=True)}
    return [v for v in fullaudio.cached_videos() if v not in notated | evals | set(C.BAD_TONIC_VIDEOS)]


def items(excerpts):
    z, idx, out = fullaudio._cache(), fullaudio.index(), []
    for v in pool():
        f0, conf, hop = z[f"{v}|f0"], z[f"{v}|conf"], float(z[f"{v}|hop"])
        thr = np.quantile(conf[f0 > 0], CONF_QUANTILE)
        dur = len(f0) * hop
        for t0 in np.linspace(EDGE * dur, (1 - EDGE) * dur - EXCERPT_S, excerpts).round(2):
            n = int(round(EXCERPT_S / features.HOP))
            a = int(round(t0 / hop))
            f, c = features.on_grid(f0[a:], hop, n), features.on_grid(conf[a:], hop, n)
            hz = np.where((f > 0) & (c >= thr), f, 0.0)
            mask = (f <= 0) | (c >= thr)
            x = features.extract("cqt", idx[v].path, float(t0), float(t0) + EXCERPT_S)
            m = min(len(x), n)
            out.append(dict(blocks=[x[:m]], hz=hz[:m], mask=mask[:m]))
    return out


@lru_cache(maxsize=2)
def load(name="small"):
    st = STUDENTS[name]
    head = adapt.Head([features.B["cqt_bins"]], width=st["width"], layers=st["layers"])
    head.load_state_dict(torch.load(str(OUT).format(name)))
    return head.eval()


def main(name="small"):
    st = STUDENTS[name]
    its = items(st["excerpts"])
    lab = sum(int(i["mask"].sum()) for i in its)
    print(f"{len(pool())} recordings, {len(its)} excerpts, {sum(len(i['hz']) for i in its) * features.HOP / 3600:.1f} h, "
          f"{lab / sum(len(i['hz']) for i in its):.0%} of frames pseudo-labelled", flush=True)
    head = adapt.fit(its, steps=st["steps"], size=dict(width=st["width"], layers=st["layers"]),
                     log=lambda m: print(m, flush=True))
    out = str(OUT).format(name)
    torch.save(head.state_dict(), out)
    print(f"-> {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
