
## Data

- See CLAUDE.md for the dataset we've been using so far -- we'll call this the "small" dataset with only 50 raags. This was generated as in `~/Repos/icm-shruti-analysis/raag-identifier/raagdataset/`
- For the purpose of this effort, we'll be creating an "extended" val-and-test-only dataset. Make a subfolder called raagdataset-extended in this folder.
    - This will include all the raags in the libmogra 0.5.0 DB, which<br>
        (a) Have a populated aaroha, avaroha, vaadi, samvadi, mukhyanga (pakad), nyas (vishranti) fields. The rest of the fields are optional for inclusion.
        (b) Have at least 3 distinct recordings by distinct performers available on youtube. You may check this when running the dataset building script.
    - This will be compatible with the "small" dataset, in that there will be no leakage either way.
        - Clips in the small's train are not in the extended's val/test
        - Clips in the small's test may be (and preferably should be) in the extended's test
        - You may use the clip's youtube ID as a unique identifier
    - As for the format of this dataset: Locally, this will mimic the small's format. You may also reuse the "fullaudios" folder if you deem it safe.
        - However for uploading, we'll need to take a call on whether to upload audio I do not posses the copyright to? Or to upload youtube timestamps (keep start and end times as a new column in the dataset) and admit to scraping youtube data.
        - Do not upload at first, we'll come to this later.
- We will need tonic annotations for this too. Follow the same procedure as before -- I shall run the `annotate_tonics.py` script and label things myself.
- Once we have this dataset, we'll figure out huggingface uploading and creating a note-histogram-only baseline.


## Model

- `~/Repos/icm-shruti-analysis/raag-identifier/best-model-09-01/` is our current best on the "small". Do not edit it.
- `~/Repos/icm-shruti-analysis/raag-identifier/` also has a histogram-based baseline that we shall use here too.


## The Problem

As a human, I have the ability to recognize never-heard-before raags, just going by some basic info about them. I'd like to train a model to do the same.

Say we envision an audio space (AS), some latent space (LS), and raag info space (RS).
`best-model-09-01` goes from AS straight to classification. RS to classification is trivial. I as a human may classify raags purely off of AS (via my own latent representation of them) but occasionally leverage RS (e.g. "this has a komal g, so def not raag X, must be raag Y").
My hunch is, that we can train representations that go `AS <-> LS` and `LS <-> RS` on the "small" dataset. And then classify based on `LS`... or `RS` ... or something like that!

TBH I don't really know how autoencoders work. I don't have a good mental model for how bidirectional they are, or whether my rambling is principled at all. You shall be wearing the hat of a senior PhD student / postdoc and help me formulate the path ahead for this problem `:)`.


## The Experiments' Sketch

1. Concretize the problem and understand what we should be training and learning.
2. Build and train a classifier on the small dataset as per this model. Essentially, we're "bottlenecking" the information from `AS` to only what is accessible via `RS`, for the lack of a better way to put it. My hunch is that this'll do better than a naive histogram, but not as good as the `best-model-09-01`.
3. Pick this model based on val scores, and report test scores of this on "small".
4. Adapt this model to have access to all the raag info of our "extended" set of raags. TBH decide how to go about this too -- I'm not sure whether this captures my framing well.
5. Zero-shot eval with this on the extended val & test data given raag info. Report scores.

---

# The Path

*Added by Claude, 2026-12-24, last revised 2026-12-25 after two rounds of models. Everything above is Neeraja's framing. Status lives in [plan.md](plan.md).*

**In short:** this is zero-shot learning with class descriptions, where each raag's description is its libmogra entry. We train `AS <-> LS <-> RS` on small's 50 raags, then name any of 117 raags using two kinds of evidence: how close the clip sits to the raag in LS, and whether the swars heard fit the raag's info. On raags the model never heard, that beats the DB alone: 0.51 against 0.21 on small's hidden raags, and **0.46 against 0.13 on 62 truly unseen raags** from extended. See [what the models taught us](#what-the-models-taught-us).


## The setup: zero-shot learning with class descriptions

| | in our case |
|---|---|
| class | a raag |
| class description | its libmogra entry: aaroha, avaroha, vaadi, samvadi, mukhyanga, nyas |
| seen classes | small's 50 raags: audio + description |
| unseen classes | 67 more raags: description only, no audio in training |
| at test time | a clip + its annotated Sa, and all 117 descriptions. Never which raag the clip is. |

**One hard rule:** nothing in the model may belong to a specific raag (no per-raag weights or biases). A raag exists only through its description. That is what lets a new one plug in.


## The model: a first version

A starting point, not the final design. Fixed: the hard rule above, the folds, scoring out of all 117, and the "DB only" bar. Everything inside the arrows can be swapped, see [other models to try](#other-models-to-try).

```
                    E_a                    E_r
   audio (AS) ───────────────►  LS  ◄─────────────── raag info (RS)
        │                       │ │
        │          D_a          │ │          D_r
        │   pitch histogram ◄───┘ └───► raag info
        │
        └──► swar reader ──►  "R yes, g yes, G no, ..."  ──►  compared with raag info
```

**1. The description.** Two pieces to start with, 12 numbers each: which swars the raag uses, and how much weight each gets across mukhyanga + aaroha + avaroha. Then the ordered parts: aaroha and avaroha separately, nyas, vaadi, samvadi, and a 12x12 table of note-to-note moves from the phrases. The ordered parts wait for stage 3, because a pitch histogram has no order to match them against.

**2. The two encoders.** `E_a` takes a clip to a point in LS (about 32 numbers), `E_r` takes a description to a point in the same space. All audio features are relative to the annotated Sa.

**3. The two decoders.** These make it an autoencoder on both sides. From any point in LS, `D_r` rebuilds the raag info and `D_a` rebuilds the pitch histogram. Crossing over is the interesting part: audio -> LS -> raag info, and raag info -> LS -> "what should this raag sound like?" We rebuild the histogram, not raw audio, since raag info cannot explain the singer or the tabla. This follows aligned autoencoders ([Schönfeld 2019](https://arxiv.org/abs/1812.01784)).

**4. The swar reader.** This is your "it has a komal g, so it can't be raag X". One small detector, used for each of the 12 swars in turn. It hears only the audio within 150 cents of that swar and answers: is it in the raag, and how heavily?

**Training,** all on small's train split:

| loss | what it teaches |
|---|---|
| match | a clip lands nearer its own raag's description than the other training raags' |
| rebuild info | a point in LS, from either side, decodes to the right raag info |
| rebuild melody | a point in LS, from either side, decodes to the right pitch histogram |
| descriptions only | the RS side also autoencodes all 117 descriptions, with no audio |
| swar reader | each swar: present or absent, and its weight |

**Naming the raag:**

```
score(clip, raag) =  closeness of clip and raag in LS          "sounds like X"
                   + fit of the swars heard to the raag's info  "can't be X, it has a komal g"
```

The second term acts as a veto. If the reader is 97% sure it heard komal g, every raag without one loses about 3.5 points, and every raag with one loses almost nothing.

**Going from 50 to 117 raags** (sketch item 4): run `E_r` on the 67 new descriptions and add them as candidates. The "descriptions only" loss is how the model gets to know all the raag info beforehand. No unseen audio is involved.


## Does it work? The probe

Small's train split only. I hid 10 raags at a time, trained on the other 40, and named clips out of all 117. Chance is 0.009. "Seen" means new recordings of the training raags.

| top-1 / top-5 | hidden raags, one 20 s clip | hidden, 5 clips averaged | seen, one clip | seen, 5 clips |
|---|---|---|---|---|
| DB only, nothing learned | 0.21 / 0.49 | 0.30 / 0.62 | 0.21 / 0.48 | 0.29 / 0.61 |
| LS only | 0.26 / 0.57 | 0.39 / 0.74 | 0.37 / 0.68 | 0.53 / 0.83 |
| swar reader only | 0.32 / 0.65 | 0.48 / 0.79 | 0.36 / 0.69 | 0.52 / 0.82 |
| **LS + swar reader** | **0.35 / 0.67** | **0.51 / 0.82** | **0.44 / 0.74** | **0.62 / 0.86** |

- **LS + swar reader beats DB only on hidden raags by 0.145** (95% interval +0.077 to +0.209, resampling raags).
- **The descriptions do the work.** Give every raag some other raag's description and hidden raags fall to 0.008, which is chance.
- **It also beats the usual closed-set model.** The histogram baseline from `best-model-09-01` can only name raags it trained on. Choosing from those 40, it gets 0.48 on seen raags and LS + swar reader gets 0.57.

*"DB only" compares the clip's 12-swar histogram straight to the DB. Inputs are cached Essentia pitch histograms; the networks are tiny. 15 overlapping folds (5 folds x 3 shuffles). The design was picked on earlier shuffles of the same 50 raags, so expect some shrinkage on extended. Code: [zeroshot/](zeroshot/), all tables: [results/stage1.md](zeroshot/results/stage1.md).*


## What the models taught us

Every model was compared on small's folds, and each round's final one was picked there. Then they were scored on the phase 1 clips: 189 snippets of 62 raags with no audio anywhere in training.

| top-1 per clip | small, hidden | small, seen | extended, unseen |
|---|---|---|---|
| DB only | 0.21 | 0.21 | 0.13 |
| LS + swar reader, as drawn above | 0.35 | 0.44 | 0.25 |
| better versions of both, + a "move matcher", on histograms | 0.43 | 0.47 | 0.32 |
| the same, + LS and swar reader on the CQT (four models) | 0.51 | 0.56 | 0.42 |
| **one CQT network with all three parts** | **0.51** | **0.56** | **0.46** |

On unseen raags the one network beats DB only by 0.33 (95% interval +0.23 to +0.43). The right raag is in its top 5 for 80% of clips. It ties with the four models added up, so it replaces them.

1. **LS works once it has a slot per swar.** One point per raag gave `E_r` 40 examples to learn from. Now LS holds 12 slots, one per swar, and the same small encoders and decoders serve them all. That gives 480 examples, and hidden raags went from 0.26 to 0.38.
2. **Better ears matter most.** The same two parts on the CQT, trained from scratch, add about 0.10 on unseen raags.
3. **Learn how to compare, too.** 22 shared numbers for how much each part of the raag info counts take "DB only" from 0.21 to 0.33. Aaroha counts most. Vaadi, samvaadi and nyas get almost nothing, at least from 20 s clips.
4. **Training harder on raags that share all their swars helps on small, not yet on new raags.** Choosing only among such raags, small's hidden ones went from 0.61 to 0.66. Extended's unseen ones stayed at 0.54, where guessing gets 0.27.


## PI hat: the critique

1. **The bar is "DB only", not chance.** Every result gets compared to 0.21, not to 0.009.
2. **LS now carries over to new raags, but it doesn't add to the swar reader.** On the CQT, LS alone gets 0.44 on unseen raags and the swar reader 0.44. Together they get 0.43. They seem to learn the same thing, so what LS can know that a swar reader can't is the real research question here.
3. **LS uses descriptions partly as name tags.** With the wrong descriptions, the 12-slot version on histograms still names 36% of clips from *seen* raags, against 46% with the right ones. The one network does this much less: 11%, against 57%. It can learn "this sound goes with that tag" without understanding the tag. So only hidden and unseen raags show whether it reads the descriptions.
4. **The bottleneck is 50 descriptions, not 1810 clips.** Whatever learns from whole raags memorises them. What worked was sharing: one small network used for all 12 swars.
5. **Never name raags with `D_r`.** Read out of LS, raag info scored 0.52 on seen raags and 0.04 on hidden ones: it recites the descriptions it memorised. Hence the separate swar reader, which cannot know which raag it is hearing. *(From the throwaway version.)*
6. **The decoders barely earn their place.** With 12 slots they add 0.024 on hidden raags (+0.007 to +0.042), and nothing we can measure on unseen ones (+0.010, -0.015 to +0.031).
7. **Swars alone won't finish the job.** 58 of the 117 raags share their exact swar set with another one; Bihag, Hameer, Kamod and Nand sit in a group of nine. On unseen raags the one network gets 0.64 when the swar set is unique and 0.26 when it's shared. Only order and emphasis separate those. But they aren't the main problem yet: 18% of the misses name a raag with the same swars, and 52% name one that differs by two or more. And our first try at order added only 0.01.
8. **Phase 1 is one recording per raag.** So one performer each, and wide intervals: 0.46 could be anything from 0.36 to 0.55.
9. **Small's test has been scored by every August run**, so it is a reference rather than a fresh test. The new seen recordings in extended are the fresh one.


## Other models to try

The first version hard-codes some music theory: which parts of the raag info matter, and that a swar is a thing to listen for. That came from the komal g example, and we shouldn't overfit to it. These let the model work out for itself what matters:

| | what changes |
|---|---|
| **Implicit raag info** | `E_r` reads the raw DB entry as a string of symbols, and is never told what a swar, a vaadi or a samvadi is. It learns its own representation. 50 entries are too few to learn that from, so it first trains on all 197 DB entries: hide some symbols, guess them back. No audio involved. |
| **Implicit on both sides** | As above, and no swar reader either. One network looks at the clip and the raag info together and answers "do these two go together?", trained on right and wrong pairs. |
| **Run it backwards** | From the raag info, predict what a clip should sound like. Pick the raag whose prediction fits the clip best. |

Each one only has to produce `score(clip, raag info)`, so they all run on stage 1's folds and land in the same table.

**Tried, 2026-12-25:** none of them carry over yet. On hidden raags, implicit raag info gets 0.18, implicit on both sides 0.10 and backwards 0.22, against 0.21 for DB only. On seen raags the implicit ones reach 0.37 and 0.29, so they memorise the 40 entries. Telling the model which pitch each swar is didn't help (0.07 hidden, 0.43 seen). More raags with audio would be the way back to this, not a bigger network.

*PI hat:* an implicit model must discover, from 50 raags, that the symbol `g` means "300 cents above Sa". The swar reader is told this, and also gets 12 training examples per clip in place of one. So I expected implicit to start behind, and it did. It was worth trying because it could use things in the raag info that we wouldn't think to encode.


## The stages

| stage | what | sketch item |
|---|---|---|
| **1. Real code** ✅ | The probe on pitch histograms: frozen folds, histogram baseline, DB only, LS, swar reader, both. | 1 |
| **Any time after 1** ✅ | The [other models](#other-models-to-try), implicit raag info first. | 1 |
| **2. Better ears** ✅ | Replace the histogram input with the Sa-anchored CQT network (same shape as `best-model-09-01`, trained from scratch), feeding both LS and the swar reader. Also try averaging it with stage 1. It must earn this: a crude CQT summary did not help in the probe. | 2 |
| **3. Order** ✅ first try | Let the audio side hear note-to-note moves, and add the ordered parts of the description to match. | 2 |
| **4. Pick and report** ✅ 0.58, September's best 0.50 | Choose on val, refit on all of small's train, score small's test once, next to the histogram and `best-model-09-01`. | 3 |
| **5. All 117 raags** ✅ | Add the 67 descriptions as candidates. Done from stage 1 on. | 4 |
| **6. Zero-shot** unseen val ✅ | Report on extended val and test. | 5 |

**What "val" means in stages 1-4.** Two things, both inside small's train split: held-out *recordings* of the training raags, and held-out *raags*. We choose on the harmonic mean of the two, so a model can't win by being good only at raags it knows. Extended val is reported, never tuned on, per this folder's rules.

Stage 2 costs about 10 min per training run on your Mac, so about 50 min per 5-fold setting.


## The extended dataset

Val and test only, **split by recording**. 117 raags pass criterion (a): 50 seen + 67 unseen. **113 of them pass criterion (b) too: 50 seen + 63 unseen.** DevGandhar was dropped later, on Neeraja's call, so extended has 50 + 62. It stays among the 117 names the model can answer with. Small stays frozen.

| recordings per raag | already have | val | test |
|---|---|---|---|
| 50 seen | 1 (small's test) | 1-2 fresh | that one + 1-2 fresh |
| 62 unseen | 0 | 1-2 | 2-3 |

I've assumed the same 1-2 / 2-3 target for the unseen raags. A raag with only 3 usable recordings, the minimum in criterion (b), gives 1 to val and 2 to test. The search found 514 new recordings to use: 5 per raag for all but Hemashree (4) and Sundarkauns (3).

Four unseen raags fall short of 3 performers on YouTube: Devashree (1), Dhanashree (Bhairavi Ang) (1), Pancham Jogeshwari (0) and Saraswati Kedar (0). They have no audio, but stay among the 117 names the model can answer with.

**Samples:** each recording gives 3 snippets of 20-60 s, cut by the same rule as small's test clips, or 2 if it is too short for 3 that don't overlap. All snippets of a recording stay in the same split and share its Sa.

**No leaks:**
- None of small's 362 train recordings enter extended. Small's test recordings go to extended *test*, never val.
- **Two of small's 50 test recordings are left out:** the same audio is in small's train under another YouTube ID (Malkauns, Hariprasad Chaurasia; Bhairav, Bhimsen Joshi). Those two raags get one extra fresh recording. Small stays frozen, so its test scores carry this small leak.
- The YouTube ID is the identifier, but the same performance is often uploaded twice under different IDs. So the build also searches for each new recording's audio inside every other recording of the same raag, small's included.
- The recordings hand-flagged as unusable while building small v1 go on a skip list.

**Steps.** The code is in [raagdataset-extended/](raagdataset-extended/), adapted from the original `raagdataset/`:
1. **Search**, `1_search_download.ipynb`: writes `candidates.csv` with title, channel and link. It checks that the title names the right raag, since some names contain others (Kamod / Tilak Kamod, Puriya / Puriya Kalyan).
2. **Skim**: Claude fills in the performer from each title, you correct it and strike out anything wrong. Raags that miss criterion (b) drop out here.
3. **Download**, same notebook: up to 5 recordings per raag, each by a different performer.
4. **Tonics**, `annotate_tonics.py`, in three phases: (1) one val recording per unseen raag, so we can start probing; (2) the rest of val; (3) test. You listen and hum as before. New: `x` rejects a recording (speech, wrong raag), and the notebook then picks a replacement.
5. **Build**, `2_build.ipynb`: cuts the snippets and checks for leaks, val only until phase 3 is done. The split is by recording and fixed in `split.csv`. Same local format as small, plus `performer`, `start` and `end` columns. New downloads get their own folder; the existing `fullaudios` is only read.
6. **Upload: later,** as you said.


## How we'll score

- **Three numbers, always out of 117:** unseen raags, seen raags, and their harmonic mean, the usual zero-shot summary ([Xian 2017](https://arxiv.org/abs/1707.00600)).
- **Per clip and per recording,** top-1 and top-5, plus the graded musical score from `utils/musical_eval.py`.
- **Error bars** by resampling raags. Models are compared on the same folds.
- **Success:** beating DB only on unseen raags, with an interval that excludes zero.

**For the write-up:** a quick search found work that *clusters* unseen raags ([ISMIR 2025](https://arxiv.org/abs/2411.18611)), and none that *names* them from descriptions. That needs a proper literature check before we call it new.
