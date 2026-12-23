# Comparison viewer

One audio, one moving cursor, and what each off-the-shelf model heard, a lane each: Neeraja's
notation, Melodia, CREPE, Basic Pitch, YourMT3+, YMT3+. 20 notated training clips, 15-20 s each.

## Open it

**Without a server:** double-click `viewer_standalone.html` (27 MB; tested in a Chromium browser). It
holds everything, audio included, so it is not in git: keep your own copy.

**With the server**, from `pakad-matcher/`, then go to http://localhost:8766:

```bash
poetry run python -m transcribers.viewer
```

## Use it

| do | to |
|---|---|
| `space` | play / pause |
| click a lane | jump there |
| drag across a lane | loop that stretch (`esc` clears it) |
| `[` | speed: 1x, 0.75x, 0.5x |
| `←` `→` | previous / next clip |
| `w` | pitch range: around the lead, or everything (bass, high strings) |
| the buttons beside a lane | show / hide an instrument, or Basic Pitch's own notes |

Grey line = Melodia, in every lane. Outlined boxes = the notes our adapter took as the lead. Dashed
notation = the pitch track disagrees. Under each name: the swar at the cursor, and cents off it.
The notation may be moved by whole octaves to match the lead; the header says so.

## Rebuild it

Clips are listed in `config.VIEWER_CHUNKS`. After changing them:

```bash
poetry run python -m transcribers.viewer_export
```

```bash
poetry run python -m transcribers.viewer --save
```

The first re-runs the models on new clips only (YourMT3+ and YMT3+ take 10 s to 2 min per clip); the
second rewrites `viewer_standalone.html`. Background and findings: `../../transcriber/plan.md`
§ Comparison viewer.
