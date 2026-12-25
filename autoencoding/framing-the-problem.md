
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