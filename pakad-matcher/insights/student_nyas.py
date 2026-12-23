"""I8: does the self-trained big student's "silent" score help find nyas pauses?

    poetry run python -m insights.student_nyas

The learned nyas detector (detect.py) scores every note end from Melodia-based cues. Here two
cues are added per note end, from the big student (../transcriber head self-trained to imitate
Melodia, transcribers/selftrain.py; it reads only the spectrogram, and never saw these clips'
recordings): its mean P(silent) over the AFTER_S after the note, and how much that exceeds its
mean over the note's last BEFORE_S. Both variants are refitted per fold, leave-one-clip-out over
train + validation, exactly as insights.evaluate; test is not touched. Terms: DATA.md.
"""

import json

import numpy as np

import config as C
import fullaudio
from insights import detect, evaluate
from transcribers import probe  # noqa: F401  (puts ../ on sys.path)
from transcriber import features  # noqa: E402

AFTER_S, BEFORE_S = 0.3, 0.2
STUDENT = "big"


def silent(it):
    """P(silent) per contour frame of the clip, from the student."""
    ch = it["clip"]
    p = probe.student(features.extract("cqt", fullaudio.index()[ch["video"]].path, ch["t0"], ch["t1"]),
                      STUDENT)[:, -1]
    return features.on_grid(p, features.HOP, len(it["cents"])) if it["hop"] == features.HOP else \
        p[np.minimum((np.arange(len(it["cents"])) * it["hop"] / features.HOP).round().astype(int), len(p) - 1)]


def candidates(it, use_student):
    base = detect.nyas_candidates(it["cents"], it["hop"], it["read"], it["loud"], it["voice"])
    if not use_student:
        return base
    s, h = it["silent"], it["hop"]
    out = []
    for sw, t, x in base:
        e = int(round(t / h))
        after = float(np.mean(s[e:e + max(1, int(AFTER_S / h))])) if e < len(s) else 0.0
        before = float(np.mean(s[max(0, e - int(BEFORE_S / h)):e])) if e > 0 else 0.0
        out.append((sw, t, np.concatenate([x, [after, after - before]])))
    return out


def fit(items, use_student):
    X, y = [], []
    for it in items:
        c = candidates(it, use_student)
        if c:
            X += [v[2] for v in c]; y += list(detect.label_candidates(c, it["lab"]["nyas"]))
    model = detect._model().fit(np.array(X), np.array(y))
    pred = lambda thr: lambda it: predict(it, model, thr, use_student)
    thr = max(detect.D["thresholds"], key=lambda t: evaluate.nyas_f1_events(items, pred(t)))
    return pred(thr)


def predict(it, model, thr, use_student):
    c = candidates(it, use_student)
    if not c:
        return []
    p = model.predict_proba(np.array([v[2] for v in c]))[:, 1]
    return [(s, t) for s, t, _ in detect.nms([(v[0], v[1], q) for v, q in zip(c, p) if q >= thr])]


def main():
    items = evaluate.load("train") + evaluate.load("validation")
    for it in items:
        it["silent"] = silent(it)
    print(f"{len(items)} clips (train + validation), leave-one-clip-out")
    res = {}
    for name, use in (("learned (Melodia cues)", False), ("learned + student silence", True)):
        ev = {}
        for i, it in enumerate(items):
            ev[id(it)] = fit(items[:i] + items[i + 1:], use)(it)
        r = evaluate.nyas_score(items, lambda it: ev[id(it)])
        res[name] = r
        print(f"  {name:28s} nyas F1 {r['f1']:.3f} (detect P {r['detect_precision']:.2f} "
              f"R {r['detect_recall']:.2f}, swar right {r['swar_right']:.2f}, {r['events']} ev / {r['marked']})")
    (C.INSIGHTS_DIR / "student_nyas_val.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
