"""Data for the static site (GitHub Pages): site/data.json.

Every number comes from the Streamlit app's own functions (streamlit_app.py):
the app is imported with NPB_APP_BASE_URL pointing at this checkout, so it reads
the same data/projections/*.csv and roster_current.py that the app read from
GitHub raw, picks the season with config.displayed_years, and its loaders are
called here. The result of a finished season comes from the registered scoring
(research/team_<year>/). tests/test_site_data.py checks the equality.

This script only reads files. It never calls a projection script's main() and
writes nothing but the output file.

    python -m site_build.build --out _site/data.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_app():
    """Import streamlit_app reading this checkout's files (not GitHub raw)."""
    os.environ["NPB_APP_BASE_URL"] = ROOT.as_uri() + "/"
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    import logging
    logging.getLogger("streamlit").setLevel(logging.ERROR)
    import streamlit_app as app
    if app.BASE_URL != os.environ["NPB_APP_BASE_URL"]:
        raise RuntimeError(f"streamlit_app was imported before with BASE_URL {app.BASE_URL}")
    return app


def num(x, nd: int | None = None):
    """JSON-safe number (NaN -> None)."""
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v):
        return None
    return round(v, nd) if nd is not None else v


# --- per-player records ------------------------------------------------------------

def _ci(row, stat: str):
    if row.get(f"bayes_{stat}_lo80") is None or _isnan(row.get(f"bayes_{stat}_lo80")):
        return None
    return [num(row[f"bayes_{stat}_{k}"]) for k in ("lo95", "lo80", "hi80", "hi95")]


def _isnan(x) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


HITTER_COLS = {"PA": ".0f", "AVG": ".3f", "OBP": ".3f", "SLG": ".3f", "OPS": ".3f", "HR": ".0f", "RBI": ".0f", "H": ".0f",
               "BB": ".0f", "SO": ".0f", "SB": ".0f", "wOBA": ".3f", "wRC+": ".0f", "wRAA": "+.1f"}
PITCHER_COLS = {"IP": ".0f", "ERA": ".2f", "WHIP": ".2f", "W": ".0f", "SV": ".0f", "SO": ".0f", "FIP": ".2f", "K_pct": ".1f",
                "BB_pct": ".1f", "K_BB_pct": ".1f", "K9": ".2f", "BB9": ".2f", "HR9": ".2f"}


def _text(x, fmt: str) -> str:
    """Baseball notation: .264, not 0.264 (three decimals only)."""
    s = f"{x:{fmt}}"
    return s.removeprefix("0") if fmt == ".3f" else s


def player_record(app, row, kind: str) -> dict:
    """One player: every column as [number, text], and "main", the forecast that was
    published before the season (bayes_OPS / bayes_ERA; the Marcel value when there is none)."""
    cols, stat, fmt = (HITTER_COLS, "OPS", ".3f") if kind == "h" else (PITCHER_COLS, "ERA", ".2f")
    v = {c: [num(row[c]), _text(row[c], f)] for c, f in cols.items() if not _isnan(row[c])}
    has = not _isnan(row.get(f"bayes_{stat}"))
    x = float(row[f"bayes_{stat}"] if has else row[stat])
    v["main"] = [x, _text(x, fmt)]
    return {"p": row["player"], "fz": app._fuzzy(row["player"]), "team": row["team"], "dy": int(row.get("data_years", 3)),
            "age": None if _isnan(row.get("age")) else int(row["age"]), "ci": _ci(row, stat) if has else None, "v": v}


# --- the finished season -----------------------------------------------------------

def season_why(year: int, root: Path = ROOT) -> dict | None:
    """Where the forecast of a season came from, in wins (research/team_<year>/why.py); an explanation, not a scoring."""
    d = root / "research" / f"team_{year}"
    if not (d / f"why_{year}.json").exists():
        return None
    q = json.loads((root / "research/team_backtest/result.json").read_text(encoding="utf-8"))
    old, new = q["width"]["S0_W0"], q["width"][f"{q['adopted_centre']}_{q['adopted_width']}"]
    return {**json.loads((d / f"why_{year}.json").read_text(encoding="utf-8")),
            "past": {"n": q["n"], "mae": [q["mae"]["S0"], q["mae"][q["adopted_centre"]]], "reading": q["reading"], "n_w": old["n"], "in80": [old["k80"], new["k80"]], "half": [old["len80"] / 2, new["len80"] / 2]},
            "per_ops": json.loads((d / "audit" / "runs_per_ops.json").read_text())["runs_per_ops"]}


def season_result(year: int, root: Path = ROOT) -> dict | None:
    """The registered scoring of the team forecast (research/team_<year>/, frozen before the
    season, scored once after it), or None while the season has not been scored."""
    import pandas as pd
    d = root / "research" / f"team_{year}"
    if not (d / f"score{year}.json").exists():
        return None
    s = json.loads((d / f"score{year}.json").read_text(encoding="utf-8"))
    st = pd.read_csv(d / f"standings_{year}.csv").set_index("team")
    teams = []
    for t in s["per_team"]:
        r = st.loc[t["team"]]
        if int(r["W"]) != t["W"]:
            raise RuntimeError(f"{t['team']}: standings and score{year}.json disagree")
        teams.append({"team": t["team"], "lg": t["league"], "rank": int(r["rank"]), "W": int(r["W"]), "L": int(r["L"]), "T": int(r["T"]),
                      "med": t["median_wins"], "r80": [t["wins_80ci_lo"], t["wins_80ci_hi"]], "r95": [t["wins_95ci_lo"], t["wins_95ci_hi"]],
                      "p1": t["p_pennant"], "p6": t["p_last"]})
    return {"teams": sorted(teams, key=lambda t: (t["lg"], t["rank"])), "k80": s["T5_k_inside_80"], "k95": s["T5_k_inside_95"],
            "mae": {"model": s["T1_mae_median_wins"], "pyth": s["F3_pythagorean"], "prev": s["F2_previous"], "const": s["F1_constant"]}}


# --- build -------------------------------------------------------------------------

def build(app=None) -> dict:
    app = app or load_app()
    data = app.load_all()
    mh = app._ensure_hitter_saber(data["marcel_hitters"], data)
    mp = app._ensure_pitcher_saber(data["marcel_pitchers"])
    if mh.empty or mp.empty:
        raise RuntimeError("marcel_hitters / marcel_pitchers did not load")
    for key in ("pythagorean", "team_sim", "bayes_hitters", "bayes_pitchers", "foreign_hitters", "foreign_pitchers"):
        if data[key].empty:
            raise RuntimeError(f"{key} did not load")
    if "wOBA" not in mh.columns:
        raise RuntimeError("league_constants.json missing or for another DATA_END_YEAR")

    mh = mh.reset_index(drop=True)
    mp = mp.reset_index(drop=True)
    year = int(app.TARGET_YEAR)
    sim = data["team_sim"].sort_values(["league", "median_wins"], ascending=[True, False])
    forecast = [{"team": r["team"], "lg": r["league"], "med": float(r["median_wins"]),
                 "r80": [float(r["wins_80ci_lo"]), float(r["wins_80ci_hi"])], "r95": [float(r["wins_95ci_lo"]), float(r["wins_95ci_hi"])],
                 "p1": float(r["p_pennant"]), "p3": float(r["p_cs"]), "p6": float(r["p_last"])} for _, r in sim.iterrows()]
    results = {}
    for y in range(year - 1, year + 1):
        r = season_result(y)
        if r:
            results[str(y)] = r
    if str(year) in results:
        a = {t["team"]: (t["med"], t["r80"], t["r95"]) for t in results[str(year)]["teams"]}
        if a != {t["team"]: (t["med"], t["r80"], t["r95"]) for t in forecast}:
            raise RuntimeError("the scored forecast is not the published one")

    # Past seasons: the Marcel wins (from 2018) and the wins expected from that year's own runs
    # Places come from the official table: equal records are not equal places (2022 Pacific League).
    import pandas as pd
    st = pd.read_csv(sorted((ROOT / "data" / "raw").glob("npb_standings_*.csv"))[-1], encoding="utf-8-sig")
    place = {(int(r["year"]), r["team"]): int(r["rank"]) for _, r in st.iterrows()}
    pyth, hist = data["pythagorean"], {}
    for y in sorted(int(v) for v in pyth["year"].unique()):
        df, _ = app.historical_year(data, y)
        rows = []
        for lg in ("CL", "PL"):
            part = sorted((r for _, r in df[df["league"] == lg].iterrows()), key=lambda r: place[y, r["team"]])
            rows += [{"team": r["team"], "lg": lg, "rank": place[y, r["team"]], "W": int(r["W"]), "L": int(r["L"]), "pred": num(r["pred_W"]),
                      "pyth": float(r["pyth_W_npb"]), "rs": int(r["RS"]), "ra": int(r["RA"])}
                     for r in part]
        hist[str(y)] = rows

    first = [{"kind": k, "p": r["player"], "fz": app._fuzzy(r["player"]), "team": r["team"], "origin": str(r.get("origin_league", "")),
              "prev": _text(r[prev], pf), "main": [float(r[f"bayes_{stat}"]), _text(r[f"bayes_{stat}"], f)], "ci": _ci(r, stat)}
             for k, df, prev, pf, stat, f in (("h", data["foreign_hitters"], "prev_wOBA", ".3f", "OPS", ".3f"),
                                              ("p", data["foreign_pitchers"], "prev_ERA", ".2f", "ERA", ".2f"))
             for _, r in df.iterrows()]
    from translations import TEAM_NAME_EN
    missing = app._get_missing_players(data)
    return {
        "year": year,
        "teams": {"order": app.CENTRAL_TEAMS + app.PACIFIC_TEAMS, "central": app.CENTRAL_TEAMS, "en": TEAM_NAME_EN},
        "variant": [list(map(chr, app._VARIANT_MAP.keys())), [chr(v) for v in app._VARIANT_MAP.values()]],
        "forecast": forecast, "results": results, "hist": hist, "why": season_why(year),
        "h": [player_record(app, row, "h") for _, row in mh.iterrows()],
        "p": [player_record(app, row, "p") for _, row in mp.iterrows()],
        "first": first, "missing": {t: missing.get(t, []) for t in app.TEAMS},
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = build()
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB): season {out['year']}, "
          f"{len(out['h'])} batters, {len(out['p'])} pitchers, results {list(out['results'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
