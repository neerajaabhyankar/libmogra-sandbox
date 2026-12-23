# transcriber -- other ways to hear the lead melody

**Goal.** Replace or improve the first step of `../pakad-matcher` -- Melodia's pitch track -- with
newer transcription models, and see whether the downstream tasks get better (phrase matching,
aarohi/avarohi, nyas). Our audio: one lead (voice, or a solo instrument) over a tanpura drone, a
harmonium-like melodic accompaniment and tabla. Only the lead matters.

**Rules** (`CLAUDE.md`): imports go one way, `pakad-matcher` → `transcriber`; one subfolder per
model; ask before downloads and long runs; choose on training/validation, test once.

## Glossary

| term | meaning |
|---|---|
| **lead** | the main melodic line: the singer, or the solo instrument. Not tanpura, harmonium, tabla |
| **track** | a pitch value (Hz, 0 = silent/unvoiced) every `hop` seconds: what Melodia gives |
| **note events** | (start, end, pitch) triples, often with an instrument label: what MT3-style models give |
| **adapter** | the code that turns a model's own output into a lead **track** (`contract.py`) |
| **source** | which pitch track `pakad-matcher` runs on: `melodia` (today) or a model here |
| **segments** | the time ranges `pakad-matcher` needs for choosing (notated chunks, validation spans, training/validation insight clips), padded with context |

## Design

```
transcriber/                         (this folder; imports nothing from pakad-matcher)
  contract.py       Track, Note; notes -> track; the adapter interface
  cache.py          run a model over (audio path, segments) -> cache/<model>/<key>.npz
  models/<name>/    adapter.py + README.md (outputs, adaptation, cost), one per model

pakad-matcher/
  config.py         PAKAD_PITCH_SOURCE=<model> switches the pitch track and the results folder
  fullaudio.py      contour() reads the chosen source; every script downstream is unchanged
  transcribers/
    segments.py     the time ranges each source must cover (no test ranges until the final pick)
    run.py          transcribe segments -> fit reader on notation -> phrase val -> insight val
    <model>/results/  that source's reader.json, s7_choice.json, insights/ ... (same files as results/)
```

Why a switch rather than new pipelines: the reader fit, phrase matcher, test2 and insights all
read pitch through `fullaudio.contour()`. Swapping what it returns reuses every line of them, and
each source's numbers land in its own folder, next to the Melodia ones in `results/`.

**Note-event models** become tracks by holding each lead note's pitch over its duration (as S13
did with the reader's notes); microtonal detail is lost, which is part of what gets measured.

**Per model, the same steps** (all on training/validation):
1. Adapter: model output → lead track. Pick the lead (instrument label, or melody selection from
   a polyphonic output); optional separation front-end (`../raag-identifier/source-separation`).
2. Reader refit on notation with this source (`fit_reader.py`) → misread rate (held out by recording).
3. Phrase matching on validation (`s7.py --val`), insights on train+validation (`insights.evaluate --val`).
4. Compare with Melodia on the same numbers. Only the final pick is scored on test, once.
5. If promising: adapt (fine-tune / low-rank adaptation) on the notation's per-note times
   (`annotations/adjusted_notations.jsonl`, training split only; recordings never straddle).

## Candidates

| model | what it outputs | lead / multi-track | singing in training? | cost here (M1, 16 GB) | status |
|---|---|---|---|---|---|
| **CREPE** (`torchcrepe`, installed) | track, 10 ms, 20-cent bins + confidence | monophonic: follows the loudest pitch | yes (incl. MIR-1K, MedleyDB) | ~17 s / 30 s on MPS; no download | 🟨 adapter ready; full run skipped for now (Neeraja: CREPE was tried elsewhere) |
| **Basic Pitch** (Spotify, 2022, Apache-2.0) | 3 maps at ~86 frames/s: pitch salience (3 bins per semitone ≈ 33 c), note, onset → note events with pitch bends | polyphonic, no instrument labels: the lead must be selected | partly (vocal datasets in its mix) | ~1 s / 30 s on CPU | 🔄 installed; adapter + calibration done; pakad-matcher run going |
| **YourMT3+** (2024, GPL-3.0, PyTorch Lightning) | note events with instrument labels, incl. a **singing voice** class | multi-track by design: take the voice/lead program | yes (vocal datasets) | ~8.6 s / 30 s on MPS, 22 s load; 562 MB checkpoint | 🔄 vendored; adapter (worker process) done; transcribing |
| **MT3** (Google, 2022, Apache-2.0, JAX/T5X) | note events with instrument labels | multi-track | **no** singing in its training sets | needs git-HEAD flax, seqio, t5x, note-seq + TensorFlow-pinned tensorflow-text: would re-pin the shared env's TensorFlow/numpy | 🟥 blocked (2026-10-07). Stand-in: YourMT3's "YMT3+" checkpoint (an MT3-architecture model, trained with voice) |
| **Transcription with Transformers** (Magenta, 2021) | piano note events | piano only | no | as MT3 | 🟥 skip: piano-only; MT3 is its multi-instrument extension |

Worth adding beyond the list (to discuss): **RMVPE** (vocal pitch straight from a mixture, built
for singing over accompaniment) and a CREPE/Basic Pitch fine-tune on our notation.

## Adaptation: probe the inner layers, then fine-tune (2026-10-07)

`<prompt>`
Great. Just one thing I'd like to add while you do the adaptation -- like a hint -- melodia gives us a continuous pitch curve and not discrete notes. Maybe we want something that has some of the properties of melodia? Not saying continuity is the thing to enforce, but you may wanna figure out some metric space in which departure from melodia is penalized (e.g. jumpiness or something idk that's for you to judge). Even if my labels are as discrete as they can be, that's my annotation capability's limitation -- I still hear the meends that I can't write down.
Anyway just a point to keep it in mind -- don't overhaul your plan. Continue.
`</prompt>`


**Why.** Off the shelf, every model is worse than Melodia downstream (`../pakad-matcher/transcribers/compare.md`).
Their *final* outputs are the problem as much as the models: semitone-snapped notes, piano-style
note decisions. Their inner representations may still carry what we need.

**Labels.** Neeraja's notation with per-note times (`../pakad-matcher/annotations/adjusted_notations.jsonl`,
training split only; 43 recordings, 3,527 notes). Per 10 ms frame: the notated swar's pitch from Sa
(equal temperament, with octave; tracker-independent, so no model is favoured) on note frames;
"silent" on frames of a notated chunk outside every notated stretch; ignored elsewhere.

**Head.** A small network over per-frame feature blocks → a score per 20-cent pitch bin
(50–1600 Hz) plus "silent" (`adapt/`). Decoded to a track: best bin, refined by its neighbours.

**Steps.**
0. ✅ **Label octave fixed (found 2026-10-07):** in 21 of 44 notated recordings Melodia sits an
   octave (20) or two (1) above the notation's octave -- the annotated Sa is likely an octave low
   for those voices. Plan: per recording, shift the label octave by the mode of (Melodia − notation)
   over notes where they agree in pitch class (8% of such notes disagree with their recording's
   mode). Done in `probe.octave_shift()`. Baselines (pitch acc / pitch-class acc / voicing recall /
   false voicing): Melodia 0.704 / 0.795 / 0.942 / 0.394; basic_pitch 0.554 / 0.619 / 0.756 / 0.682.
1. ✅ **Probes, backbones frozen** (`features.py`, `adapt.py`, `../pakad-matcher/transcribers/probe.py`;
   head trained on GPU -- 12x faster than CPU). Results 2026-10-07 (`../pakad-matcher/transcribers/probe/`):

   | held out by recording | pitch acc | pitch-class | voiced | false voicing |
   |---|---|---|---|---|
   | Melodia, no head | **0.704** | **0.795** | 0.942 | 0.394 |
   | Basic Pitch adapter, no head | 0.554 | 0.619 | 0.756 | 0.682 |
   | head on cqt / bp / melodia | 0.465 / 0.543 / 0.584 | 0.541 / 0.617 / 0.664 | | |
   | head on ymt3 / ymt3plus encoders | 0.371 / 0.424 | 0.454 / 0.477 | | |
   | head on melodia + cqt / bp / cqt+bp | 0.628 / 0.604 / 0.624 | 0.722 / 0.700 / 0.700 | 0.919 / 0.898 / 0.904 | 0.401 / 0.437 / **0.369** |
   | head on melodia + ymt3 / ymt3plus | 0.619 / 0.548 | 0.706 / 0.615 | 0.894 / 0.839 | 0.367 / **0.358** |

   **Read:** (a) the head itself loses accuracy -- given Melodia alone it scores 0.584, not ≥ 0.704;
   so every head row is handicapped. (b) Relative to "head on melodia", the encoders add about what
   a raw spectrogram adds (+0.035 for ymt3, +0.044 for cqt; ymt3plus −0.036). Their inner layers carry
   no pitch information a spectrogram does not. (c) Every extra block lowers false voicing.
1b. 🔄 **Residual head** (Neeraja: go, 2026-10-07): Melodia's track is a fixed prior added to the head's
   output scores; the last layer starts at zero, so the untrained head reproduces Melodia (checked:
   same voicing, median 0.4 c apart) and training learns only corrections. ✅ Ran 2026-10-07 --
   **negative, and puzzling:** training makes it *worse* than its own starting point. Pitch acc:
   res:melodia 0.583 (untrained = Melodia 0.704), +cqt 0.614, +ymt3 0.601, +ymt3plus 0.574,
   +cqt+bp 0.612. So the training signal itself pulls away from what is right on held-out
   recordings. Suspects to check next (cheap, no new runs needed first): label timing (per-note times
   are re-aligned guesses, `f0_agrees`=False notes placed between neighbours), the 8% of notes whose
   octave disagrees with their recording's shift, silent labels in gaps the voice actually fills,
   too many steps (overfitting the 3 training folds). Score the head on its *training* folds too.
   **Diagnosed (2026-10-07): memorisation.** One split, res:melodia: training folds 0.945 (Melodia
   0.696) vs held out 0.578 (Melodia 0.732). Timing is minor: Melodia is right 0.725 in note middles,
   0.680 at note edges.
1c. ✅ **Against memorisation:** early stopping (`stop:`; step count chosen on a training fold held
   out inside each split, never the scored fold) and transposition augmentation (`aug:`; crops
   shifted ±3 semitones, inputs and labels together; Melodia and spectrogram blocks only).
   Results 2026-10-07 (pitch acc / pitch-class / voiced / false voicing; Melodia 0.704 / 0.795 / 0.942 / 0.394):
   res:stop:melodia 0.679 / 0.766 / 0.922 / 0.403 · +aug 0.679 / 0.773 / 0.942 / 0.405 ·
   res:stop:melodia+cqt **0.695 / 0.783** / 0.932 / 0.393 · +aug 0.694 / 0.788 / 0.940 / 0.426 ·
   res:stop:melodia+ymt3 0.680 / 0.767 / 0.921 / **0.384**. Early stopping picks 50–100 steps almost
   everywhere: the best a head can do is barely move off Melodia. **Nothing beats Melodia**; the
   YourMT3+ encoder adds nothing a spectrogram does not. With 43 notated recordings, the labels are
   the limit, not the backbones. blocks = spectrogram, Basic Pitch maps, Melodia track,
   and combinations. Scored held out by recording (4 folds) on the frame metrics below.
2. 🔄 **YourMT3+ / YMT3+ encoder states as blocks** `ymt3` (128 dims / 18.6 ms, perceiver latents
   averaged) and `ymt3plus` (512 / 8 ms): the worker's "E" request; < 1 s per 30 s (no decoding).
2b. ✅ **Self-training** (Neeraja: go, 2026-10-07): a spectrogram-only head (`cqt`) first learns to
   imitate Melodia's confident frames on unlabelled audio -- 600 × 30 s excerpts (5 h) from the 60
   recordings never notated nor used in any evaluation (25 h) -- then is fine-tuned on the notation
   with early stopping (`../pakad-matcher/transcribers/selftrain.py`, probe prefix `pre:`). Melodia
   is a teacher only, never an input, so the head cannot simply copy it.
   Results 2026-10-07 (pretraining 20,000 steps, 20 min; pitch / pitch-class / voiced / false voicing):
   spectrogram head from scratch 0.481 / 0.562 / 0.847 / 0.521 · self-trained, not fine-tuned 0.482 /
   0.591 / 0.779 / **0.347** · + fine-tuned 0.551 / 0.646 / 0.879 / 0.526 · + fine-tuned with
   transposition **0.586 / 0.663** / 0.867 / 0.471 · Melodia 0.704 / 0.795 / 0.942 / 0.394.
   **Self-training helps (+0.105 over scratch) but the student stays well below its teacher**
   (imitation loss plateaued at ~1.1): the head is small and saw 5 of the 25 h.
2c. ✅ **Student as a block** (Neeraja: do both, 2026-10-08): the residual Melodia head gets the
   small student's output scores (`student`) as an extra block, with and without spectrogram and
   transposition. Results 2026-10-08 (pitch / pitch-class / voiced / false voicing): +student 0.655 /
   0.755 / 0.919 / **0.375** · +student, aug 0.695 / 0.784 / 0.941 / 0.400 · +student+cqt 0.689 / 0.778 /
   0.936 / 0.395 · +student+cqt, aug **0.697 / 0.787 / 0.944** / 0.397 · Melodia 0.704 / 0.795 / 0.942 /
   0.394. **Ties Melodia, does not beat it.** Early stopping again picks 50–100 steps mostly.
2d. ✅ **Big student:** all 25 h (50 excerpts per recording), width 256, 6 layers, 60,000 steps
   (`selftrain.py big`; 13 h wall clock incl. laptop sleep). Results 2026-10-09 (pitch / pitch-class /
   voiced / false voicing): not fine-tuned 0.490 / 0.544 / 0.690 / **0.214** · fine-tuned (stop, aug)
   0.626 / 0.701 / 0.909 / 0.614 (small student: 0.586) · residual Melodia + big student (aug) **0.700**
   / 0.783 / 0.945 / 0.390 · + cqt 0.684 / 0.773 / 0.929 / 0.382 · Melodia 0.704 / 0.795 / 0.942 / 0.394.
   **Pitch: a bigger student helps (+0.04) but nothing beats Melodia.** One open lead: the un-tuned
   big student says "silent" far more carefully (false voicing 0.214 vs 0.394) at lower recall
   (0.690 vs 0.942) -- a different operating point, not yet shown better.
2e. ✅ **Student silence as a nyas cue** (I8, `../pakad-matcher/insights/student_nyas.py`, 2026-10-09):
   negative. Learned nyas detector, leave-one-clip-out on the 17 train+val insight clips: Melodia cues
   F1 0.409 (reproduces the frozen number) vs + big student's P(silent) after/before each note end
   0.383 -- it finds more pauses (recall 0.59 vs 0.47) but more false ones (precision 0.50 vs 0.60).

**Where adaptation stands (2026-10-09):** nothing tried beats Melodia -- probes on inner layers,
residual corrections, early stopping, transposition, self-training (small and big), student as
input or as a nyas cue. Best ties: residual Melodia + big student 0.700 vs 0.704. The limit is
labelled data (43 notated recordings); the backbones add nothing a spectrogram does not.
3. 🟥 **Low-rank adaptation (LoRA)** of an encoder: not justified -- frozen, no encoder beats the
   spectrogram, and the regularised heads cannot beat Melodia with this much labelled data. LoRA
   adds far more trainable weights than the head that already overfits.
4. 🟥 **Downstream:** the best probes become pitch sources (`probe_<blocks>`) for the pakad-matcher
   pipeline. Notated recordings get predictions from the fold model that never saw them.

**Frame metrics** (held out by recording; on notation frames):
- *pitch accuracy* = share of note frames where the output is voiced and within 50 c of the label (= the right swar and octave);
- *pitch-class accuracy* = the same, with octave errors forgiven;
- *voicing recall* = share of note frames output as voiced;
- *false voicing* = share of "silent" frames output as voiced.

## Comparison viewer (2026-12-23)

**Goal.** Hear one audio while a cursor moves over Melodia's track and every off-the-shelf model's
output. Off-the-shelf only: no adaptation heads, no students.

```bash
cd ../pakad-matcher && poetry run python -m transcribers.viewer     # http://localhost:8766
```

**What it shows.** 20 notated chunks of 15-20 s (`pakad-matcher/config.VIEWER_CHUNKS`; training split
only; 12 voice, 8 instrumental; some picked for Neeraja's comments, e.g. harmonium over the voice). Six
lanes, y-axis in swars from Sa, Melodia in grey behind each:

| lane | raw output | drawn as |
|---|---|---|
| Neeraja's notation | swars with per-note times | boxes; dashed where the pitch track disagrees |
| Melodia | one continuous pitch track | line |
| CREPE | one continuous pitch track + confidence | line, paler where less confident |
| Basic Pitch | polyphonic pitch-salience map, no instrument labels; note events with bends | faint map + our lead path as a line; its own notes behind a toggle |
| YourMT3+, YMT3+ | note events per instrument, whole semitones, no bends | boxes coloured by instrument, tabla as ticks; a toggle per instrument; outlined = taken as the lead |

**Code** (in `../pakad-matcher/transcribers/`, since it needs the notation and Melodia's track):
`viewer_export.py` (raw outputs -> `pakad-matcher/cache/viewer/`, not committed; skips what exists),
`viewer.py` (read-only server on annotate_app's handler), `viewer.html`.

**Done**
- ✅ Chunks picked, in config
- ✅ Raw outputs exported for all four models (YourMT3+ 15 min, YMT3+ 6 min, CREPE 5 min, Basic Pitch < 1 min)
- ✅ Page and server; `viewer_standalone.html`, one 27 MB file with the audio inside (not committed: keep a
  copy). How to open, use and rebuild: `../pakad-matcher/transcribers/VIEWER.md`
- ✅ Checked: exported leads match the October cache (same voicing, <= 0.3 c on every clip;
  CREPE 4 c on the one clip it had);
  cursor within 40 ms of the audio; loop, seek, speed, clip links

**Found on the way** (observations on 20 clips, not a score)
- **Melodia jumps an octave up in places.** Durga_madhya_68 (Bhimsen Joshi): on about 75% of the
  frames where both are voiced, CREPE and Basic Pitch each sit an octave below it, where the notation
  is too. AheerBhairav_madhya_65 (sitar): the same on over a third of frames.
- 🟨 **`probe.octave_shift()` is wrong for some chunks.** It sets one octave per recording from Melodia
  alone. Letting Melodia, CREPE and Basic Pitch vote per chunk (what the viewer does) changes 2 of 20:
  AheerBhairav_madhya_65 and Bageshree_alap_00. So some adaptation labels were an octave off, and
  *pitch accuracy* above is somewhat unreliable, probably in Melodia's favour; *pitch-class accuracy*
  forgives octaves and still puts Melodia first. Not re-run.
- The harmonium has no fixed label: YourMT3+ calls it piano or organ in some clips, strings in others.
- YourMT3 worker ran out of GPU memory after ~10 clips; it now frees memory after each request.

## Steps

- ✅ Folder, `CLAUDE.md`, this plan, model survey (2026-10-07)
- ✅ Infrastructure: `contract.py`, `cache.py`, `config.py`; the `pakad-matcher` switch, `segments.py`, `run.py` (smoke-tested)
- 🟨 CREPE end to end (no download): adapter works (`models/crepe/README.md`); full run (~45 min transcription + reader refit) waiting for Neeraja's go
- ✅ Installs via poetry (2026-10-07): `basic-pitch[onnx]` (macOS marker: plain `poetry add` would have downgraded TensorFlow 2.17 → 2.11 through basic-pitch's Linux-only pins), `lightning`, `einops`, `deprecated`. YourMT3+ code + checkpoint vendored (538 MB). HT-Demucs weights were already cached.
- ✅ Separation front-end: source `<model>+<backend>` (e.g. `basic_pitch+demucs`) in `cache.py`, reusing `../raag-identifier/source-separation`
- ✅ Basic Pitch end to end (2026-10-07): worse than Melodia on every validation number (`../pakad-matcher/transcribers/compare.md`); fewer voiced frames → many deleted notes and choppy pauses. Next: tune `voiced_salience` / `jump_cost` on notation
- 🔄 YourMT3+ transcription of the choosing ranges (~4–5 h: decoding slows with dense accompaniment notes), then end to end
- 🔄 MT3 stand-in `ymt3plus` (Neeraja 2026-10-07: skip MT3 -- no singing in its training); checkpoint 518 MB, ~28 s / 30 s
- 🔄 Separation variants (Neeraja: run them): `basic_pitch+demucs`, `yourmt3+demucs`, `ymt3plus+demucs`
- Queue: GPU transcriptions one at a time; each source's reader/phrase/insight steps start when its transcription ends
- 🟥 Adaptation on notation

## Log

- **2026-10-07** -- folder set up; survey above (sources: the four papers/repos Neeraja listed).
  Infrastructure + CREPE adapter; one notated range: CREPE vs Melodia median 10 c apart where both voiced.
