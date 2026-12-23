"""YourMT3+ in its own process: its code has top-level `config`, `model` and `utils` packages that
would collide with the caller's (pakad-matcher's `config`, raag-identifier's `utils`).

Protocol on stdin/stdout, per request: one command byte (b"N" notes, b"E" encoder states), an
8-byte little-endian sample count, then that many float32 samples (16 kHz mono). Answers:
  N  one JSON line: [[is_drum, program, onset, offset, pitch], ...]
  E  one JSON line {"shape": [frames, dims], "hop_s": h}, then frames x dims float32 bytes --
     the encoder's last hidden states (perceiver latents averaged), one row per encoder frame. Started by
adapter.py; `python -m transcriber.models.yourmt3.worker <checkpoint key>` (a key of
config.YOURMT3["checkpoints"]) with the vendor dir as working dir.
"""

import gc
import importlib.machinery
import json
import sys
import types

import numpy as np
import torch

from transcriber import config as C

P = C.YOURMT3
sys.path[:0] = [str(P["vendor"] / "amt" / "src"), str(P["vendor"])]
_wandb = types.ModuleType("wandb")        # their training logger: only wandb.Table is touched,
_wandb.__spec__ = importlib.machinery.ModuleSpec("wandb", None)   # to build a log table, so a
_wandb.Table = lambda *a, **k: None       # do-nothing placeholder stands in (nothing is logged)
sys.modules.setdefault("wandb", _wandb)

from model_helper import load_model_checkpoint  # noqa: E402
from utils.audio import slice_padded_array  # noqa: E402
from utils.event2note import merge_zipped_note_events_and_ties_to_notes  # noqa: E402
from utils.note2event import mix_notes  # noqa: E402

SR = 16000


def notes(m, audio):
    n_in = m.audio_cfg["input_frames"]
    seg = slice_padded_array(torch.from_numpy(audio)[None], n_in, n_in)
    seg = torch.from_numpy(seg.astype("float32")).to(C.DEVICE).unsqueeze(1)
    with torch.no_grad():
        tokens, _ = m.inference_file(bsz=P["batch"], audio_segments=seg)
    starts = [n_in * i / SR for i in range(seg.shape[0])]
    per_ch = []
    for ch in range(m.task_manager.num_decoding_channels):
        zipped, _, _ = m.task_manager.detokenize_list_batches([a[:, ch, :] for a in tokens], starts,
                                                              return_events=True)
        per_ch.append(merge_zipped_note_events_and_ties_to_notes(zipped)[0])
    return mix_notes(per_ch)


def encoder_states(m, audio):
    """(frames, dims) last hidden states of the encoder over consecutive input segments."""
    n_in = m.audio_cfg["input_frames"]
    seg = slice_padded_array(torch.from_numpy(audio)[None], n_in, n_in)
    seg = torch.from_numpy(seg.astype("float32")).to(C.DEVICE).unsqueeze(1)
    out = []
    with torch.no_grad():
        for i in range(0, len(seg), P["batch"]):
            h = m.encoder(inputs_embeds=m.pre_encoder(m.spectrogram(seg[i:i + P["batch"]])))
            h = h["last_hidden_state"]
            h = h.mean(2) if h.dim() == 4 else h                 # (B, T, latents, D) -> (B, T, D)
            out.append(h.float().cpu().numpy())
    h = np.concatenate(out)
    return h.reshape(-1, h.shape[-1]), n_in / SR / h.shape[1]


def main():
    out = sys.stdout
    sys.stdout = sys.stderr                     # their prints must not corrupt the protocol
    m = load_model_checkpoint(args=list(P["checkpoints"][sys.argv[1]]), device="cpu").to(C.DEVICE)
    out.write("ready\n"); out.flush()
    stdin = sys.stdin.buffer
    while len(cmd := stdin.read(1)) == 1:
        audio = np.frombuffer(stdin.read(4 * int.from_bytes(stdin.read(8), "little")), np.float32).copy()
        if cmd == b"E":
            h, hop = encoder_states(m, audio)
            out.write(json.dumps(dict(shape=h.shape, hop_s=hop)) + "\n"); out.flush()
            out.buffer.write(np.ascontiguousarray(h, np.float32).tobytes())
        else:
            ns = notes(m, audio)
            out.write(json.dumps([[n.is_drum, n.program, n.onset, n.offset, n.pitch] for n in ns]) + "\n")
        out.flush()
        gc.collect()
        if C.DEVICE == "mps":
            torch.mps.empty_cache()             # decoder caches otherwise pile up across requests


if __name__ == "__main__":
    main()
