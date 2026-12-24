"""Team forecasts of 2018-2025 made only from the years before each season: does the simulation get better when
runs follow OPS as steeply as they really do, and how wide do the ranges have to be? Rules: PREREG.md (frozen first).

    python research/team_backtest/backtest.py <dir with the restricted tables, layout data/raw/...> --resolution   # forecasts only; compares none with a result
    python research/team_backtest/backtest.py <dir> --score                                                       # once; writes result.json, refuses a second run"""
import hashlib, json, os, sys, unicodedata
from pathlib import Path
os.environ["NPB_DATA_END_YEAR"] = "2025"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import marcel_projection as M
import team_simulation as T
from roster_current import _fuzzy

RAW, TARGETS, WIDTH = Path(sys.argv[1]) / "data/raw", range(2018, 2026), range(2020, 2026)
G, NONE = T.NPB_GAMES, pd.DataFrame()
Z = {80: 1.2816, 95: 1.96}
INPUTS = {"npb_hitters_2015_2025.csv": "1895a8e4d6981eb280eba392f6206096", "npb_pitchers_2015_2025.csv": "5d0571cc2b12008eccf33e0e917e6c5b",
          "npb_rosters_2018_2025.csv": "aee08884ca41ab9fc81a04fc73ca3e76", "npb_player_birthdays.csv": "8b650e866907afde98788e70134dc653"}
plain = lambda name: unicodedata.normalize("NFKC", str(name))              # one spelling per character before anything is joined by name


def tables():
    for f, md5 in INPUTS.items():
        if hashlib.md5((RAW / f).read_bytes()).hexdigest() != md5:
            raise SystemExit("not the registered input: " + f)
    M.RAW_DIR = RAW                                                      # birthdays (a date of birth is no result)
    read = lambda f: pd.read_csv(RAW / f, encoding="utf-8-sig")
    born = {plain(k): v for k, v in M.load_birthdays().items()}
    M.load_birthdays = lambda: born
    h, p, ro = M.load_hitters(), M.load_pitchers(), read("npb_rosters_2018_2025.csv")
    for d in (h, p):
        d.columns = [c.lstrip("\ufeff") for c in d.columns]
    for d in (h, p, ro):
        d["player"] = d.player.map(plain)
    return h, p, ro, pd.read_csv(ROOT / "data/raw/npb_standings_2015_2025.csv", encoding="utf-8-sig"), pd.read_csv(ROOT / "data/projections/npb_park_factors.csv", encoding="utf-8-sig")


def slope(h, st):
    """% more runs per 1% more OPS, team seasons against the average of their year (as audit/runs_per_ops.py)."""
    q = h.dropna(subset=["PA", "OPS"])
    g = q.assign(w=q.PA * q.OPS).groupby(["year", "team"])[["w", "PA"]].sum()
    m = st.merge((g.w / g.PA).rename("ops").reset_index(), on=["year", "team"])
    x, y = np.log(m.ops), np.log(m.RS / m.G)
    x, y = x - x.groupby(m.year).transform("mean"), y - y.groupby(m.year).transform("mean")
    return float((x * y).sum() / (x ** 2).sum())


def equal(st):
    """Wins with a tie as half a win, over 143 games."""
    return (st.W + st.D / 2) / st.G * G


def pyth_sd(st):
    """What runs scored and allowed leave open, in wins of 143."""
    k = T.NPB_PYTH_EXP
    return float(np.sqrt(((equal(st) - G * st.RS ** k / (st.RS ** k + st.RA ** k)) ** 2).mean()))


def inputs(year, h, p, ro):
    """Marcel of the players on the roster of that year, from the three seasons before it."""
    teams = ro[ro.year == year].groupby(ro.player.map(_fuzzy)).team.agg(set)
    mh, mp = M.marcel_hitter(h[h.year < year], year), M.marcel_pitcher(p[p.year < year], year)
    out, lost = [], []

    def place(name, last):                                                # one name on several rosters: the player's own last team, or nobody
        t = teams.get(_fuzzy(name), set())
        if len(t) > 1 and last not in t:
            lost.append(f"{name}({last})")
        return next(iter(t)) if len(t) == 1 else last if last in t else None

    for d, v, n in ((mh, "OPS", "PA"), (mp, "ERA", "IP")):
        d = d.assign(team=[place(a, b) for a, b in zip(d.player, d.team)]).dropna(subset=["team", v, n])
        out.append(d.rename(columns={v: "marcel_" + v}).assign(**{"bayes_" + v: np.nan}))
    return T.normalize_pa(out[0]), T.normalize_ip(out[1]), lost


def forecast(year, h, p, ro, st, pf):
    """{arm: DataFrame(draws)}; every quantity comes from the years before `year`."""
    past = st[st.year < year]
    b = slope(h[h.year < year], past)
    f = pf[pf.year == year - 1].set_index("team").PF_5yr.to_dict()
    mh, mp, lost = inputs(year, h, p, ro)
    run = lambda e: pd.DataFrame(T.simulate(mh, mp, NONE, NONE, park_factors=f, runs_exp=e))
    return {"S0": run(1.0), "S1": run(b)}, {"slope": b, "pyth_sd": pyth_sd(past), "n": [len(mh), len(mp)], "lost": lost}


def boot(v, cluster, n=10_000, seed=20261224):
    """Mean and 95% interval, whole league seasons drawn again."""
    k = [v[cluster == c] for c in np.unique(cluster)]
    s, m = np.array([q.sum() for q in k]), np.array([len(q) for q in k])
    i = np.random.default_rng(seed).integers(0, len(k), (n, len(k)))
    return [float(v.mean()), *map(float, np.percentile(s[i].sum(1) / m[i].sum(1), [2.5, 97.5]))]


def winkler(lo, hi, y, a):
    return (hi - lo) + 2 / a * np.clip(lo - y, 0, None) + 2 / a * np.clip(y - hi, 0, None)


def main():
    h, p, ro, st, pf = tables()
    sims, info = {}, {}
    for y in TARGETS:
        sims[y], info[y] = forecast(y, h, p, ro, st, pf)
    if sorted({len(s.columns) for a in sims.values() for s in a.values()}) != [12]:
        raise SystemExit("not twelve teams")
    if "--resolution" in sys.argv:
        d = np.concatenate([(a["S1"].median() - a["S0"].median()).values for a in sims.values()])
        print("inputs", {y: (round(i["slope"], 2), round(i["pyth_sd"], 2), i["n"]) for y, i in info.items()})
        print("left out, name on several rosters", {y: i["lost"] for y, i in info.items()})
        print("spread of the forecasts (sd, wins)", {a: round(float(np.std(np.concatenate([s[a].median().values for s in sims.values()]))), 2) for a in ("S0", "S1")})
        print("S1 - S0: mean |change|", round(float(np.abs(d).mean()), 2), "sd", round(float(d.std()), 2), "largest half-width of the MAE difference", round(1.96 * float(np.sqrt((d ** 2).mean() / len(d))), 2))
        return
    if "--score" not in sys.argv:
        raise SystemExit(__doc__)
    out = HERE / "result.json"
    if out.exists():
        raise SystemExit("already scored; never score twice")
    for line in (HERE / "MD5SUMS.txt").read_text().split("\n"):
        if line and hashlib.md5((ROOT / line.split("  ")[1]).read_bytes()).hexdigest() != line.split("  ")[0]:
            raise SystemExit("changed after the freeze: " + line)
    st = st.assign(y=equal(st))
    rows = []
    for y in TARGETS:
        real, prev = (st[st.year == q].set_index("team") for q in (y, y - 1))
        for t in real.index:
            rows.append({"year": y, "lg": real.league[t], "team": t, "real": real.y[t], "prev": prev.y[t], "const": G / 2, **{a: float(sims[y][a][t].median()) for a in ("S0", "S1")},
                         **{"sd_" + a: float(sims[y][a][t].std()) for a in ("S0", "S1")}, "raw": real.W[t] / real.G[t] * G})
    d = pd.DataFrame(rows)
    c = (d.year.astype(str) + d.lg).values
    err = {a: (d[a] - d.real).abs() for a in ("S0", "S1", "const", "prev")}
    res = {"n": len(d), "slopes": {y: round(i["slope"], 3) for y, i in info.items()}, "pyth_sd": {y: round(i["pyth_sd"], 3) for y, i in info.items()},
           "mae": {a: float(e.mean()) for a, e in err.items()}, "primary_S1_minus_S0": boot((err["S1"] - err["S0"]).values, c), "S1_minus_const": boot((err["S1"] - err["const"]).values, c), "S1_minus_prev": boot((err["S1"] - err["prev"]).values, c),
           "raw_wins_S1_minus_S0": float(((d.S1 - d.raw).abs() - (d.S0 - d.raw).abs()).mean()),
           "slices": {k: {str(g): {a: round(float(e[i].mean()), 3) for a, e in err.items()} for g, i in d.groupby(k).groups.items()} for k in ("year", "lg")}}
    m, lo, hi = res["primary_S1_minus_S0"]
    res["reading"] = "better" if hi < 0 else "worse" if lo > 0 else "indistinguishable"
    centre = "S1" if m <= 0 and res["reading"] != "worse" else "S0"
    res["adopted_centre"] = centre
    # the ranges, 2020-2025; every added width comes from the years before
    res["width"] = {}
    for a in ("S0", "S1"):
        for w in ("W0", "W1", "W2"):
            q = []
            for y in WIDTH:
                e = d[d.year < y]
                add = {"W0": 0.0, "W1": info[y]["pyth_sd"], "W2": float(np.sqrt(max(0.0, ((e[a] - e.real) ** 2).mean() - (e["sd_" + a] ** 2).mean())))}[w]
                for x in d[d.year == y].itertuples():
                    s = float(np.hypot(getattr(x, "sd_" + a), add))
                    r = {"year": y, "add": add}
                    for lv, z in Z.items():
                        l, u = getattr(x, a) - z * s, getattr(x, a) + z * s
                        r[f"in{lv}"], r[f"wk{lv}"], r[f"len{lv}"] = l <= x.real <= u, float(winkler(l, u, x.real, 1 - lv / 100)), u - l
                    q.append(r)
            q = pd.DataFrame(q)
            res["width"][f"{a}_{w}"] = {"n": len(q), "k80": int(q.in80.sum()), "k95": int(q.in95.sum()), "len80": round(float(q.len80.mean()), 2), "len95": round(float(q.len95.mean()), 2), "wk80": float(q.wk80.mean()), "wk95": float(q.wk95.mean()), "score": float((q.wk80.mean() + q.wk95.mean()) / 2),
                                         "add": {int(y): round(float(v), 2) for y, v in q.groupby("year")["add"].first().items()}, "k80_by_year": {int(y): int(v) for y, v in q.groupby("year").in80.sum().items()}, "k95_by_year": {int(y): int(v) for y, v in q.groupby("year").in95.sum().items()}}
    res["adopted_width"] = min(("W0", "W1", "W2"), key=lambda w: res["width"][f"{centre}_{w}"]["score"])
    # what the next forecast uses, from every year 2015-2025
    e = d
    res["next"] = {"runs_exp": round(slope(h, st), 2) if centre == "S1" else 1.0,
                   "noise_sd": round({"W0": 0.0, "W1": pyth_sd(st), "W2": float(np.sqrt(max(0.0, ((e[centre] - e.real) ** 2).mean() - (e["sd_" + centre] ** 2).mean())))}[res["adopted_width"]], 2)}
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
