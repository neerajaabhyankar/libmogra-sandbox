1. Parse the table of all odav raags
2. Construct an adjacency graph.
	- each node is a raag
	- two raags are neighbors if their strings are one edit distance away
	- e.g. SRGPD has neighbor SRmPD (and also SRMPD even though G and M are two steps away)
	- however, SRGDN is NOT a neighbor, since the placement of D has also changed (it's not just editing a note)
3. Find all cycles present in this graph.
4. Find all _spanning_ cycles present in this graph.

---

## Tonnetz app (`tonnetz-app/`)

Click shrutis on a tonnetz, see which audav raags have exactly those notes.

- Open `tonnetz-app/index.html` in a browser. It is self-contained, no server needed.
- After a libmogra update: `poetry run python tonnetz-app/build_data.py` refreshes the data line inside it.
- Uses the repo's own poetry env (libmogra 0.5.0).
- Audav = aaroha + avaroha together use exactly 5 swars (so no jog). 39 of the db's 197 raags.
- Only 14 of the 39 have hypothesized shrutis; the other 25 are listed separately, matched on notes only.
- Shankara has a 5-note shruti set but isn't included: the db's aaroha/avaroha has R too.
- Not in the db, though in `all_the_odavs.csv`: girija (SGmdN), manoranjani (SrmPD).
