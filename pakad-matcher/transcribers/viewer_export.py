"""Raw outputs of the off-the-shelf transcribers on the comparison viewer's chunks.

    poetry run python -m transcribers.viewer_export            # every model, whatever is missing
    poetry run python -m transcribers.viewer_export yourmt3    # one model

../transcriber/cache keeps only each model's *lead track*; the viewer (viewer.py) also shows what
the model said before a lead was picked, so the models are re-run here. Each model hears the chunk
plus config.SEGMENT_PAD_S either side, as in run.py; the padding is cropped off afterwards.
Written to cache/viewer/<model>/<chunk>.json, times in chunk seconds, pitch in MIDI (69 = 440 Hz):

    lead     {hop, midi: [..|null], conf: [..]}      the adapter's lead track
    notes    [[instrument, t0, t1, midi, bends|null]]   bends: semitones, evenly spaced over the note
    drums    [[t0, midi]]                                YourMT3 family
    salience {hop, bins, midi0, per_semitone, data}      Basic Pitch contour map, base64 uint8,
                                                         frame by frame, low bin first
"""

import base64
import json
import sys
from functools import lru_cache

import numpy as np

import config as C
import corpus
import fullaudio
from transcribers import source  # noqa: F401  (puts ../ on sys.path)
from transcriber import cache  # noqa: E402

MODELS = ("basic_pitch", "crepe", "yourmt3", "ymt3plus")
OUT = C.CACHE_DIR / "viewer"
SALIENCE_MIDI = (36, 96)                         # kept part of Basic Pitch's map (C2 .. C7)
ONSET_THRESHOLD, FRAME_THRESHOLD = 0.5, 0.3      # Basic Pitch's own note-decision defaults
MIN_NOTE_FRAMES = 11                             # likewise (~128 ms)
# General MIDI program -> instrument family (YourMT3's GM_INSTR_CLASS_PLUS; 100/101 = singing)
FAMILIES = [(8, "Piano"), (16, "Chromatic percussion"), (24, "Organ"), (32, "Guitar"), (40, "Bass"),
            (56, "Strings"), (64, "Brass"), (72, "Reed"), (80, "Pipe"), (88, "Synth lead"), (96, "Synth pad")]


def family(program):
    if program in (100, 101):
        return "Singing voice"
    return next((name for end, name in FAMILIES if program < end), "Other")


@lru_cache(maxsize=1)
def clips():
    """The viewer's chunks: adjusted notation records, in config.VIEWER_CHUNKS order."""
    recs = {r["chunk_id"]: r for r in corpus.adjusted()}
    return [recs[c] for c in C.VIEWER_CHUNKS]


def path(model, chunk):
    return OUT / model / f"{chunk}.json"


def hz_to_midi(hz):
    with np.errstate(divide="ignore"):
        return np.where(hz > 0, 69 + 12 * np.log2(np.maximum(hz, 1e-9) / 440.0), np.nan)


def rounded(x, k=2):
    return [None if np.isnan(v) else round(float(v), k) for v in x]


def crop_track(tr, pad, seconds):
    a, b = (int(round(t / tr.hop_s)) for t in (pad, pad + seconds))
    return dict(hop=tr.hop_s, midi=rounded(hz_to_midi(tr.f0_hz[a:b])),
                conf=None if tr.confidence is None else rounded(tr.confidence[a:b]))


def crop_notes(notes, pad, seconds):
    """(name, t0, t1, midi, bends) in padded seconds -> the part inside the chunk."""
    out = []
    for name, t0, t1, midi, bends in notes:
        a, b = max(t0, pad), min(t1, pad + seconds)
        if b <= a:
            continue
        if bends:
            i = np.linspace(t0, t1, len(bends), endpoint=False)
            bends = [round(float(v), 2) for v, t in zip(bends, i) if a <= t < b] or None
        out.append([name, round(a - pad, 3), round(b - pad, 3), midi, bends])
    return sorted(out, key=lambda n: n[1])


def basic_pitch(ad, audio, pad, seconds):
    from basic_pitch.constants import FFT_HOP, FREQ_BINS_CONTOURS
    from basic_pitch.note_creation import model_output_to_notes
    maps, hop = ad.maps(audio), FFT_HOP / ad.SR
    offset = ad.P["bin_offset"] / 3                       # calibration, in semitones (its README)
    _, events = model_output_to_notes(maps, ONSET_THRESHOLD, FRAME_THRESHOLD, min_note_len=MIN_NOTE_FRAMES)
    notes = [("Note", float(t0), float(t1), int(m), [b / 3 + offset for b in bends] if bends else None)
             for t0, t1, m, _amp, bends in events]
    midi = hz_to_midi(np.asarray(FREQ_BINS_CONTOURS)) + offset
    keep = np.flatnonzero((midi >= SALIENCE_MIDI[0]) & (midi <= SALIENCE_MIDI[1]))
    a, b = (int(round(t / hop)) for t in (pad, pad + seconds))
    sal = np.clip(maps["contour"][a:b, keep] * 255, 0, 255).astype(np.uint8)
    return dict(lead=crop_track(ad.transcribe(audio, ad.SR), pad, seconds),
                notes=crop_notes(notes, pad, seconds),
                salience=dict(hop=hop, bins=len(keep), midi0=float(midi[keep[0]]), per_semitone=3,
                              data=base64.b64encode(sal.tobytes()).decode()))


def crepe(ad, audio, pad, seconds):
    return dict(lead=crop_track(ad.transcribe(audio, ad.SR), pad, seconds))


def yourmt3(model):
    def run(_ad, audio, pad, seconds):
        from transcriber import config as TC
        from transcriber.contract import notes_to_track
        from transcriber.models.yourmt3 import adapter as y
        raw = y.raw_notes(audio, model)
        lead = y.lead(raw)
        track = notes_to_track(lead, len(audio) / y.SR, TC.YOURMT3["hop_s"])
        notes = [(family(p), on, off, int(m), None) for drum, p, on, off, m in raw if not drum]
        return dict(lead=crop_track(track, pad, seconds), notes=crop_notes(notes, pad, seconds),
                    lead_instrument=family(int(lead[0].instrument)) if lead else None,
                    drums=[[round(on - pad, 3), int(m)] for drum, _p, on, _off, m in raw
                           if drum and pad <= on < pad + seconds])
    return run


RUN = dict(basic_pitch=basic_pitch, crepe=crepe, yourmt3=yourmt3("yourmt3"), ymt3plus=yourmt3("ymt3plus"))


def main(models):
    import time

    import librosa
    idx = fullaudio.index()
    for model in models:
        ad = cache.adapter(model)
        for r in clips():
            out = path(model, r["chunk_id"])
            if out.exists():
                continue
            start = max(0.0, r["t0"] - C.SEGMENT_PAD_S)
            pad, seconds, tic = r["t0"] - start, r["t1"] - r["t0"], time.time()
            audio, _ = librosa.load(idx[r["video"]].path, sr=ad.SR, mono=True, offset=start,
                                    duration=pad + seconds + C.SEGMENT_PAD_S)
            d = RUN[model](ad, audio, pad, seconds)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(d))
            print(f"{model:12s} {r['chunk_id']:28s} {len(d.get('notes', [])):4d} notes  "
                  f"{time.time() - tic:5.1f} s", flush=True)
        if model.startswith("y"):                # YourMT3 family: free this checkpoint's memory
            from transcriber.models.yourmt3 import adapter as y
            y.stop_workers()


if __name__ == "__main__":
    main(sys.argv[1:] or MODELS)
