"""How much more does a team score when its OPS is higher? 132 team seasons, 2015-2025, each against the
average of its year (log-log). The simulation uses runs = K x OPS x PA, that is 1% more OPS = 1% more runs.
    python research/team_2026/audit/runs_per_ops.py data/raw/npb_hitters_2015_2025.csv
The hitter table is not in this repository (see CLAUDE.md, "Restricted tables"). Writes runs_per_ops.json (one number and its error)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
h = pd.read_csv(sys.argv[1], encoding="utf-8-sig")
h["PA"], h["OPS"] = pd.to_numeric(h.PA, errors="coerce"), pd.to_numeric(h.OPS, errors="coerce")
h = h.dropna(subset=["PA", "OPS"])
g = h.assign(w=h.PA * h.OPS).groupby(["year", "team"])[["w", "PA"]].sum()
m = pd.read_csv("data/raw/npb_standings_2015_2025.csv", encoding="utf-8-sig").merge((g.w / g.PA).rename("ops").reset_index(), on=["year", "team"])
x, y = np.log(m.ops), np.log(m.RS / m.G)
x, y = x - x.groupby(m.year).transform("mean"), y - y.groupby(m.year).transform("mean")
b = (x * y).sum() / (x ** 2).sum()
se = np.sqrt(((y - b * x) ** 2).sum() / (len(m) - m.year.nunique() - 1) / (x ** 2).sum())
out = {"n": len(m), "runs_per_ops": round(float(b), 2), "se": round(float(se), 2), "in_the_forecast": 1}
Path(__file__).with_name("runs_per_ops.json").write_text(json.dumps(out) + "\n")
print(out)
