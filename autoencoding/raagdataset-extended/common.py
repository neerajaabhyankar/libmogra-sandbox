"""Settings and helpers shared by the two notebooks and `annotate_tonics.py`.

Uses code from outside this folder:
- `raag-identifier/utils` (imported): DB parsing, small's clip list
- `raag-identifier/raagdataset` (copied, it lives in a notebook): snippet rule, small's skip list
"""

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import regex as re
import soundfile as sf
from rapidfuzz import fuzz
from scipy.signal import fftconvolve

HERE = Path(__file__).resolve().parent
RAAG_IDENTIFIER = HERE.parents[1] / "raag-identifier"
sys.path.insert(0, str(RAAG_IDENTIFIER))

from libmogra.raagfinder.parse import RAAG_DB  # noqa: E402
from utils import dataset, raagdb  # noqa: E402

# ---- paths: ours
DOWNLOAD_DIR = HERE / "fullaudios"
DATASET_DIR = HERE / "hindustani-raag-extended"
CANDIDATES_CSV = HERE / "candidates.csv"
TONICS_CSV = HERE / "tonics.csv"
REJECTS_CSV = HERE / "rejects.csv"
SPLIT_CSV = HERE / "split.csv"

# ---- paths: small's, only ever read
SMALL_DIR = RAAG_IDENTIFIER / "hindustani-raag-small-v1.1"
SMALL_DOWNLOAD_DIR = RAAG_IDENTIFIER / "hindustani-raag-fullaudios"

# ---- programs. YouTube refuses old yt-dlp versions (403): 2026.07.04 fails, 2026.12.12 works
YT_DLP, FFMPEG = "/opt/homebrew/bin/yt-dlp", "/opt/homebrew/bin/ffmpeg"

# ---- recordings per raag, counting small's test recording: {total: how many go to val}
VAL_COUNT = {3: 1, 4: 2, 5: 2}
MIN_RECORDINGS, MAX_RECORDINGS = min(VAL_COUNT), max(VAL_COUNT)
DROPPED_RAAGS = {"DevGandhar"}  # Neeraja's call, 2026-12-25. No recordings, but models may still name it
SMALL_TEST = "small-test"  # `source` of the recordings that come from small's test split

# ---- tonics are annotated in this order
PHASES = {1: "one val recording per unseen raag", 2: "the rest of val", 3: "test"}

# ---- snippets: small's test rule (raagdataset_v1.ipynb, section 4)
SNIPPET_STARTS = [0.36, 0.51, 0.76]
SNIPPET_FRACTION, MIN_SNIPPET_SEC, MAX_SNIPPET_SEC = 0.01, 20.0, 60.0
MIN_SNIPPETS = 2
SOUND_ENDS = {  # recordings that go silent before the file ends: {video: seconds}
    "fqavnmxgAxw": 23 * 60 + 17,  # NatBhairav, Rashid Khan, file is 50:59
}

# ---- titles: raag names that only count right after "raag", and words that suggest a lesson
EVERYDAY_WORDS = ["Shree", "Shri", "Sri", "Yog", "Yoga", "Anand", "Ananda"]
LESSON_WORDS = ["tutorial", "lesson", "learn", "how to", "notation", "riyaz", "swara vistar", "karaoke"]

# ---- when two uploads may be one recording: near-equal titles, or similar titles and equal length
SAME_TITLE, SIMILAR_TITLE, SAME_SECONDS = 90, 55, 3

# ---- the same performance under two ids, by ear: chroma at 10 frames per second
MATCH_SR, MATCH_HOP = 8000, 800
MATCH_BLOCK = 1200  # frames handled at a time, to keep memory small
MATCH_MIN = 2048  # samples, one analysis window
MATCH_SEC = 20.0
# On all pairs within small's 50 raags: clear doubles score 0.76 and up, nearly all others below 0.6.
# A few flute pairs that aren't doubles reach 0.6-0.85, so listen before dropping a flagged one.
SAME_AUDIO = 0.6

# ---- flagged unusable while labelling small (raagdataset/annotate_tonics.py)
SMALL_SKIP = set("""
    0GkzyJbxCMA 5z_sUCM__uc ZWQDBjkAW-w PKUO-nqbABg A3SneqtmNog azznhT3coJE FZtu7xweL0Y
    M3DE88z0Nv8 MN7VkVPaytM 85y7SzjvCjk aUWTwQk_kUY e3iMnt28DLM k86EmhqcpUA nI7v5zCLawk
    2gJbTYxmqMA LknyChMkj3g iOtSjWMKdZI AVxwGAy1ygM G_wmgnxgK0w egHCxISQG9o SuNEIYlw9z0
""".split())

# ---- small's test recordings whose audio is also in small's train, under another id
SMALL_TEST_LEAKS = {
    "9TqCqkTmn8o",  # Malkauns, Hariprasad Chaurasia = HTXm4asuA4s
    "O0flo5ink8k",  # Bhairav, Bhimsen Joshi = cPqhyjlmlrI, NMHoLg5PxRM
}


# ---------------------------------------------------------------- raags


def eligible_raags():
    """`{folder name: Raag}` for DB entries with every field criterion (a) asks for."""
    small_names = {key: folder for folder, key in raagdb.MODEL_RAAG_KEYS.items()}
    out = {}
    for key in RAAG_DB:
        r = raagdb.Raag(key)
        if all((r.aaroha, r.avaroha, r.vaadi, r.samvaadi, r.phrases, r.nyas)):
            folder = small_names.get(key) or re.sub(r"\W", "", r.name)
            assert folder not in out, folder
            out[folder] = r
    return out


# ---------------------------------------------------------------- recordings


def video_id(filename):
    """The youtube id is the last [...] group in the downloaded filename."""
    return re.findall(r"\[([^\]]+)\]", str(filename))[-1]


def full_audios(folder):
    """`{video: path}` for every mp3 under `<folder>/<Raag>/`."""
    return {video_id(p.name): p for p in sorted(Path(folder).glob("*/[!.]*.mp3"))}


def small_clips(split):
    """Small's clips in one split, as `utils.dataset.Clip`."""
    return [c for c in dataset.load_clips(SMALL_DIR, SMALL_DIR / "tonics.csv") if c.split == split]


def read_table(path):
    """A csv as strings, so that ids and hand edits survive untouched. Empty if absent."""
    path = Path(path)
    return pd.read_csv(path, dtype=str, keep_default_na=False) if path.exists() else pd.DataFrame()


def rejected():
    """Videos Neeraja rejected while labelling, here or for small, and small's own leaks."""
    t = read_table(REJECTS_CSV)
    return SMALL_SKIP | SMALL_TEST_LEAKS | (set(t.video) if len(t) else set())


def usable(candidates):
    """Kept, not rejected, performer known, and one recording per performer in each raag."""
    ok = candidates[(candidates.keep == "y") & (candidates.performer != "")
                    & ~candidates.video.isin(rejected())]
    return ok.drop_duplicates(["raag", "performer"])


def pick(candidates):
    """Up to MAX_RECORDINGS usable recordings per raag, dropping raags short of MIN_RECORDINGS."""
    ok = usable(candidates)
    ok = ok[~ok.raag.isin(DROPPED_RAAGS)]
    ok = ok[ok.groupby("raag").video.transform("size") >= MIN_RECORDINGS]
    return ok.groupby("raag").head(MAX_RECORDINGS)


def with_split(picked):
    """`picked` plus its `split` and annotation `phase`.

    A recording's split is decided once and kept in SPLIT_CSV. If one is rejected later, nothing else
    moves: its replacement fills the gap it left. Small's test recordings are always test.
    """
    saved, here = read_table(SPLIT_CSV), full_audios(DOWNLOAD_DIR)
    split = dict(zip(saved.video, saved.split)) if len(saved) else {}
    new = []
    for raag, group in picked.groupby("raag"):
        fresh = group[group.source != SMALL_TEST].video
        room = VAL_COUNT[len(group)] - sum(split.get(v) == "val" for v in fresh)
        # downloaded ones first, then an arbitrary but repeatable order
        unassigned = sorted(set(fresh) - set(split),
                            key=lambda v: (v not in here, hashlib.md5(v.encode()).hexdigest()))
        new += [(raag, v, "val" if i < room else "test") for i, v in enumerate(unassigned)]
    if new:
        saved = pd.concat([saved, pd.DataFrame(new, columns=["raag", "video", "split"])])
        saved.to_csv(SPLIT_CSV, index=False)
        split = dict(zip(saved.video, saved.split))

    out = picked.assign(split=picked.video.map(split).fillna("test"))
    val = out[out.split == "val"].sort_values("video", key=lambda s: s.map(list(split).index))
    fast_track = val[~val.raag.isin(raagdb.MODEL_RAAG_KEYS)].drop_duplicates("raag").video
    out["phase"] = np.select([out.video.isin(fast_track), out.split == "val"], [1, 2], 3)
    return out


# ---------------------------------------------------------------- snippets


def audio_duration(path):
    f = sf.SoundFile(str(path))
    return f.frames / f.samplerate


def snippet_bounds(duration):
    """3 `(start, stop)` in seconds, 2 if a third would overlap, [] if even 2 don't fit."""
    length = float(np.clip(SNIPPET_FRACTION * duration, MIN_SNIPPET_SEC, MAX_SNIPPET_SEC))
    bounds = []
    for frac in SNIPPET_STARTS:
        start = min(frac * duration, duration - length)  # slide back rather than truncate
        if start >= (bounds[-1][1] if bounds else 0.0):
            bounds.append((start, start + length))
    return bounds if len(bounds) >= MIN_SNIPPETS else []


def recording_snippets(path):
    """`snippet_bounds` of a downloaded recording, within the part that has sound."""
    return snippet_bounds(min(audio_duration(path), SOUND_ENDS.get(video_id(path), np.inf)))


def read_audio_section(path, start, stop):
    track = sf.SoundFile(str(path))
    track.seek(int(round(track.samplerate * start)))
    return track.read(int(round(track.samplerate * (stop - start)))), track.samplerate


# ---------------------------------------------------------------- titles


def fold(text):
    """Lowercase, punctuation to spaces, and the commonest spelling variants merged."""
    text = " ".join(re.sub(r"[^\p{L}\p{M}\d]+", " ", str(text).lower()).split())
    for a, b in (("aa", "a"), ("ee", "i"), ("oo", "u"), ("w", "v")):
        text = text.replace(a, b)
    return text


def _name_patterns():
    """Every name of all 197 raags as `(pattern, keys)`, longest first. Spaces are optional."""
    names = {}
    for key, e in RAAG_DB.items():
        for n in [e.get("display_name") or key, *e.get("alt_names", []),
                  *e.get("hi_names", []), *e.get("mr_names", [])]:
            names.setdefault(fold(n).replace(" ", ""), set()).add(key)
    everyday = {fold(n) for n in EVERYDAY_WORDS}
    return [(re.compile((r"(?<=\braga? )" if n in everyday else r"(?<!\S)")
                        + " ?".join(map(re.escape, n)) + r"(?!\S)"), keys)
            for n, keys in sorted(names.items(), key=lambda x: -len(x[0])) if n]


_PATTERNS = _name_patterns()


def raags_in_title(title):
    """DB keys named in a title. The longest name wins, so 'Tilak Kamod' does not count as Kamod."""
    text, found = fold(title), set()
    for pattern, keys in _PATTERNS:
        if pattern.search(text):
            found |= keys
            text = pattern.sub("|", text)
    return found


def looks_like(title, seconds, others):
    """Ids in `others` ({video: (title, seconds)}) that may be the same recording re-uploaded."""
    return [v for v, (t, s) in others.items()
            if (sim := fuzz.token_sort_ratio(fold(title), fold(t))) >= SAME_TITLE
            or (sim >= SIMILAR_TITLE and abs(s - seconds) <= SAME_SECONDS)]


# ---------------------------------------------------------------- audio


def chroma(path, start=0.0, seconds=None):
    # ffmpeg decodes straight to 8 kHz mono; a long recording at full rate takes gigabytes
    span = ["-ss", str(start)] + (["-t", str(seconds)] if seconds else [])
    raw = subprocess.run([FFMPEG, "-v", "error", *span, "-i", str(path), "-ac", "1", "-ar", str(MATCH_SR),
                          "-f", "f32le", "-"], capture_output=True, check=True).stdout
    y = np.frombuffer(raw, dtype=np.float32)
    blocks = [y[i : i + MATCH_BLOCK * MATCH_HOP] for i in range(0, len(y) - MATCH_MIN, MATCH_BLOCK * MATCH_HOP)]
    c = np.hstack([librosa.feature.chroma_stft(y=b, sr=MATCH_SR, hop_length=MATCH_HOP, tuning=0.0)
                   [:, :MATCH_BLOCK] for b in blocks])
    c = c - c.mean(axis=1, keepdims=True)  # take out the tanpura, which every recording has
    return c / (np.linalg.norm(c, axis=0, keepdims=True) + 1e-9)


def heard_in(snippet, recording):
    """How well a snippet's chroma matches its best spot in a recording's: 1 is the same audio."""
    if snippet.shape[1] > recording.shape[1]:
        return 0.0
    scores = sum(fftconvolve(r, s[::-1], mode="valid") for r, s in zip(recording, snippet))
    return float(scores.max() / snippet.shape[1])


def same_audio(recordings, files, workers=5):
    """Every new recording's snippets, searched for in the raag's other recordings, small's train included.

    One row per (video, same_as) with the best score. True doubles are near 1.
    """
    os.environ["OPENBLAS_NUM_THREADS"] = "1"  # one maths thread per worker, or they fight and crawl
    others = {raag: set(g.video) for raag, g in recordings.groupby("raag")}
    for c in small_clips("train"):
        if c.raag in others:
            others[c.raag].add(c.video)
    fresh = [r for r in recordings.itertuples() if r.source != SMALL_TEST]
    to_load = sorted({v for r in fresh for v in others[r.raag]})
    jobs = [(r.raag, r.video, start) for r in fresh for start, _ in recording_snippets(files[r.video])]
    with ProcessPoolExecutor(workers) as pool:
        full = dict(zip(to_load, pool.map(chroma, [files[v] for v in to_load])))
        snippets = list(pool.map(chroma, [files[v] for _, v, _ in jobs], [s for *_, s in jobs],
                                 [MATCH_SEC] * len(jobs)))
    found = pd.DataFrame([(raag, v, other, heard_in(snip, full[other]))
                          for (raag, v, _), snip in zip(jobs, snippets) for other in others[raag] - {v}],
                         columns=["raag", "video", "same_as", "score"])
    return found.groupby(["raag", "video", "same_as"], as_index=False).score.max()
