"""Comparison viewer: one audio, one cursor, every off-the-shelf transcriber in its own lane.

    poetry run python -m transcribers.viewer_export     # once: the models' raw outputs
    poetry run python -m transcribers.viewer            # http://localhost:8766
    poetry run python -m transcribers.viewer --save     # one self-contained page, no server needed

Lanes: Neeraja's notation, Melodia, and each model of viewer_export.MODELS, all in semitones from
Sa. Reuses annotate_app's server (audio with byte ranges, so the browser can seek). Read-only: it
stores nothing. The notation's octave is relative (the annotated Sa is often an octave below the
voice), so each clip's notation is moved by the octave that Melodia, CREPE and Basic Pitch together
support best -- not by probe.octave_shift(), which follows Melodia alone and so inherits its
octave jumps. Pitch tracks are never moved.
"""

import base64
import io
import json
import sys
from collections import Counter
from http.server import ThreadingHTTPServer
from urllib.parse import urlparse

import numpy as np

import annotate_app
import config as C
import fullaudio
from transcribers import viewer_export as ex
from utils import raagdb

VOTERS = ("crepe", "basic_pitch")        # besides Melodia: the other continuous tracks
AGREE_SEMITONES = 0.5                    # a track votes on a note's octave if it is on that swar

PAGE = (C.TRANSCRIBERS_DIR / "viewer.html").read_text
STANDALONE = C.TRANSCRIBERS_DIR / "viewer_standalone.html"      # not committed: holds the audio


def melodia(video, t0, t1):
    z = fullaudio._cache()
    hop = float(z[f"{video}|hop"])
    a, b = int(round(t0 / hop)), int(round(t1 / hop))
    return dict(hop=hop, midi=ex.rounded(ex.hz_to_midi(z[f"{video}|f0"][a:b])))


def notation(rec, shift):
    """[[swar, t0, t1, semitones from Sa, pitch track agrees]]; notes that got no time are skipped."""
    out = []
    for seg in rec["segments"]:
        for n in seg["notes"] or []:
            sw, o = raagdb.parse_phrase([n["swar"]])
            if sw and n["t0"] is not None:
                out.append([n["swar"], n["t0"], n["t1"], sw[0] + 12 * (o[0] + shift), n["f0_agrees"]])
    return out


def octave_shift(notes, tracks, sa_midi):
    """Octaves to add to the notation: each (note, track) on the same swar votes with its gap."""
    votes = Counter()
    for tr in tracks:
        midi = np.array(tr["midi"], float)                       # None -> nan
        for _swar, t0, t1, v, _ok in notes:
            m = midi[int(t0 / tr["hop"]):int(t1 / tr["hop"]) + 1]
            if np.isnan(m).all():
                continue
            gap = np.nanmedian(m) - sa_midi - v
            if abs(gap - 12 * round(gap / 12)) <= AGREE_SEMITONES:
                votes[round(gap / 12)] += 1
    return votes.most_common(1)[0][0] if votes else 0


def clip(cid):
    rec = next(r for r in ex.clips() if r["chunk_id"] == cid)
    fa = fullaudio.index()[rec["video"]]
    sa_midi, mel = float(ex.hz_to_midi(fa.tonic_hz)), melodia(rec["video"], rec["t0"], rec["t1"])
    models = {m: json.loads(ex.path(m, cid).read_text()) for m in ex.MODELS if ex.path(m, cid).exists()}
    tracks = [mel] + [models[m]["lead"] for m in VOTERS if m in models]
    shift = octave_shift(notation(rec, 0), tracks, sa_midi)
    return json.dumps(dict(
        id=cid, raag=rec["raag"], kind=rec["kind"], video=rec["video"], lead=C.VIEWER_CHUNKS[cid],
        t0=rec["t0"], seconds=rec["t1"] - rec["t0"], comment=rec.get("note", ""),
        sa_midi=sa_midi, tonic_hz=fa.tonic_hz, octave_shift=shift,
        scale=sorted(raagdb.dataset_raags([rec["raag"]])[rec["raag"]].scale),
        notation=notation(rec, shift), melodia=mel, models=models))


def clip_list():
    return [dict(id=r["chunk_id"], raag=r["raag"], kind=r["kind"], lead=C.VIEWER_CHUNKS[r["chunk_id"]])
            for r in ex.clips()]


def flac(cid):
    """The clip's audio, base64 FLAC: lossless, so no codec delay shifts it against the cursor."""
    import soundfile
    audio, sr = soundfile.read(C.CHUNK_DIR / f"{cid}.wav")
    buf = io.BytesIO()
    soundfile.write(buf, audio, sr, format="FLAC", subtype="PCM_16")
    return base64.b64encode(buf.getvalue()).decode()


def save():
    missing = [f"{m}/{c}" for m in ex.MODELS for c in C.VIEWER_CHUNKS if not ex.path(m, c).exists()]
    if missing:
        sys.exit(f"{len(missing)} outputs missing, e.g. {missing[0]}: run transcribers.viewer_export first")
    bundle = json.dumps(dict(clips=clip_list(), data={c: json.loads(clip(c)) for c in C.VIEWER_CHUNKS},
                             audio={c: flac(c) for c in C.VIEWER_CHUNKS})).replace("</", "<\\/")
    page, slot = PAGE(), "const BUNDLE = null;"
    assert page.count(slot) == 1
    STANDALONE.write_text(page.replace(slot, f"const BUNDLE = {bundle};"))
    print(f"{STANDALONE}  {STANDALONE.stat().st_size / 1e6:.0f} MB")


class Handler(annotate_app.Handler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            return self._send(PAGE(), "text/html; charset=utf-8")
        if path == "/api/clips":
            return self._send(json.dumps(clip_list()))
        if path.startswith("/api/clip/"):
            cid = path.rsplit("/", 1)[1]
            return self._send(clip(cid)) if cid in C.VIEWER_CHUNKS else self._send("{}", code=404)
        if path.startswith("/chunkaudio/"):
            return super().do_GET()
        self._send("{}", code=404)

    def do_POST(self):                      # read-only: none of annotate_app's saves
        self._send("{}", code=404)


if __name__ == "__main__":
    if "--save" in sys.argv:
        sys.exit(save())
    print("  loading the pitch cache ...", flush=True)
    clip(next(iter(C.VIEWER_CHUNKS)))       # fills fullaudio's caches, so the first page is quick
    print(f"  comparison viewer:  http://localhost:{C.VIEWER_PORT}")
    ThreadingHTTPServer(("127.0.0.1", C.VIEWER_PORT), Handler).serve_forever()
