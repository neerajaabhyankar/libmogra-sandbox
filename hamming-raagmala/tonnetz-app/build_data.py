"""
Refresh the data embedded in index.html, from libmogra's raag db + hypothesized
shrutis. Only the `const DATA = ...` line is replaced; the rest is edited by hand.
Also writes ../all_the_odavs_lm5.csv, in the format parse_csv.py reads.

    poetry run python tonnetz-app/build_data.py

An audav raag here = aaroha and avaroha *together* use exactly 5 swars
(so audav-audav raags with more notes overall, like jog, are out).
"""

import json
import re
from pathlib import Path

from libmogra.datatypes import Swar, ratio_to_swarval
from libmogra.raagdb import RAAG_DB
from libmogra.tonnetz import GT_NODES, Tonnetz

PAGE = Path(__file__).parent / "index.html"
CSV = Path(__file__).parent.parent / "all_the_odavs_lm5.csv"
SWARS = [s.name for s in Swar]


def swar_set(entry):
    """Swars of aaroha + avaroha, saptak marks dropped, in S..N order."""
    used = {t.strip()[-1] for t in entry["aaroha"] + entry["avaroha"] if t.strip()}
    return [s for s in SWARS if s in used]


tn = Tonnetz()
nodes = [
    {
        "x": x,  # power of 3
        "y": y,  # power of 5
        "swar": str(swar),
        "ratio": str(ratio),
        "cents": round(ratio_to_swarval(ratio) * 100),
        "color": tn.get_node_color((x, y)),
    }
    for (x, y), swar, ratio in zip(
        tn.node_coordinates.tolist(), tn.node_names, tn.node_ratios
    )
]
swar_at = {(n["x"], n["y"]): n["swar"] for n in nodes}

raags = []
for key, entry in RAAG_DB.items():
    swars = swar_set(entry)
    if len(swars) != 5:
        continue
    shrutis = GT_NODES.get(key)  # None where libmogra has no hypothesis
    if shrutis is not None:
        assert sorted(swar_at[c] for c in shrutis) == sorted(swars), key
    raags.append(
        {
            "name": entry["display_name"],
            "swars": swars,
            "shrutis": shrutis,
            "aaroha": " ".join(entry["aaroha"]),
            "avaroha": " ".join(entry["avaroha"]),
        }
    )
raags.sort(key=lambda r: r["name"])

data = {"swarOrder": SWARS, "nodes": nodes, "raags": raags}
line = f"const DATA = {json.dumps(data, ensure_ascii=False, separators=(',', ':'))};"
page, n = re.subn(r"^const DATA = .*$", lambda _: line, PAGE.read_text(), flags=re.M)
assert n == 1, "expected exactly one `const DATA = ...` line in index.html"
PAGE.write_text(page)
print(
    f"{PAGE.name}: {len(raags)} audav raags, "
    f"{sum(r['shrutis'] is not None for r in raags)} with hypothesized shrutis"
)

# one row per note set: 12 swar columns, upper S, raag name(s)
by_set = {}
for r in raags:
    by_set.setdefault(tuple(r["swars"]), []).append(r["name"].lower())
rows = [
    [s if s in swars else "" for s in SWARS] + ["S", " / ".join(names), ""]
    for swars, names in sorted(by_set.items(), key=lambda kv: [SWARS.index(s) for s in kv[0]])
]
CSV.write_text("".join(",".join(row) + "\n" for row in rows))
print(f"{CSV.name}: {len(rows)} note sets")
