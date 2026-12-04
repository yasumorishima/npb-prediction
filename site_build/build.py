"""Data for the static site (GitHub Pages): site/data.json.

Every number comes from the Streamlit app's own functions (streamlit_app.py):
the app is imported with NPB_APP_BASE_URL pointing at this checkout, so it reads
the same data/projections/*.csv and roster_current.py that the app read from
GitHub raw, picks the season with config.displayed_years, and its loaders,
selections, tables and card / radar builders are called here. The site only
looks values up (tests/test_site_data.py checks the equality).

This script only reads files. It never calls a projection script's main() and
writes nothing but the output file.

    python -m site_build.build --out _site/data.json
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LANGS = ("ja", "en")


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


@contextlib.contextmanager
def lang(app, code: str):
    """Run the app's builders in one language. In bare mode st.session_state does
    not work, so the app's t() / team_disp() are swapped for the same lookups."""
    from translations import TEAM_NAME_EN, TEXTS
    old_t, old_td = app.t, app.team_disp
    app.t = lambda key: TEXTS.get(code, TEXTS["ja"]).get(key, key)
    app.team_disp = (lambda team: TEAM_NAME_EN.get(team, team)) if code == "en" else (lambda team: team)
    try:
        yield
    finally:
        app.t, app.team_disp = old_t, old_td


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


# --- the app's HTML cards -> compact bar lists -------------------------------------

_BAR_RE = re.compile(
    r'<span style="width:60px;font-size:13px;color:#aaa;">(?P<label>.*?)</span>\s*'
    r'<div style="flex:1;[^"]*">\s*'
    r'<div style="width:(?P<pct>\d+)%;height:100%;background:linear-gradient\(90deg,(?P<color>#[0-9a-fA-F]{6}),[^"]*"></div>\s*'
    r'(?:<div style="position:absolute;left:(?P<avg>\d+)%;[^"]*"></div>\s*)?'
    r'</div>\s*'
    r'<span style="width:50px;[^"]*">(?P<disp>.*?)</span>',
    re.S,
)


def parse_card_bars(html: str) -> list[dict]:
    """Bars of render_hitter_card / render_pitcher_card, in order."""
    return [
        {"label": m["label"], "pct": int(m["pct"]), "avg": None if m["avg"] is None else int(m["avg"]),
         "disp": m["disp"], "color": m["color"]}
        for m in _BAR_RE.finditer(html)
    ]


def card_bars(app, row, kind: str) -> list[list]:
    """[[label_ja, label_en, pct, avg_pct, display, color], ...]"""
    render = app.render_hitter_card if kind == "h" else app.render_pitcher_card
    per = {}
    for code in LANGS:
        with lang(app, code):
            per[code] = parse_card_bars(render(row))
    ja, en = per["ja"], per["en"]
    if len(ja) != len(en) or not ja:
        raise RuntimeError(f"card bars not parsed for {row['player']}")
    out = []
    for a, b in zip(ja, en):
        assert (a["pct"], a["avg"], a["disp"], a["color"]) == (b["pct"], b["avg"], b["disp"], b["color"])
        out.append([a["label"], b["label"], a["pct"], a["avg"], a["disp"], a["color"]])
    return out


def radar(app, row, kind: str) -> list[float]:
    fn = app.render_radar_chart if kind == "h" else app.render_pitcher_radar_chart
    fig = fn(row, title=row["player"], color="#00e5ff")
    return [round(float(v), 4) for v in list(fig.data[1].r)[:-1]]


def radar_frame(app, kind: str) -> dict:
    """Axis names (ja / en) and the league-average polygon of the radar chart."""
    import pandas as pd
    fn = app.render_radar_chart if kind == "h" else app.render_pitcher_radar_chart
    dummy = pd.Series({"player": "x", "HR": 0, "AVG": 0, "OBP": 0, "SLG": 0, "ERA": 0, "WHIP": 0, "SO": 0})
    out = {}
    for code in LANGS:
        with lang(app, code):
            fig = fn(dummy, title="x", color="#00e5ff")
        out["theta_" + code] = list(fig.data[0].theta)[:-1]
        out["avg"] = [round(float(v), 4) for v in list(fig.data[0].r)[:-1]]
        out["avg_name_" + code] = fig.data[0].name
    return out


# --- per-player records ------------------------------------------------------------

def _method_kind(method: str) -> str:
    if "bma" in method:
        return "bma"
    if "marcel_only" in method:
        return "marcel"
    return ""


def _ci(row, stat: str):
    if row.get(f"bayes_{stat}_lo80") is None or _isnan(row.get(f"bayes_{stat}_lo80")):
        return None
    return [num(row[f"bayes_{stat}_{k}"]) for k in ("lo95", "lo80", "hi80", "hi95")]


def _isnan(x) -> bool:
    try:
        return math.isnan(float(x))
    except (TypeError, ValueError):
        return False


def hitter_record(app, row) -> dict:
    rec = {
        "p": row["player"], "fz": app._fuzzy(row["player"]), "team": row["team"],
        "dy": int(row.get("data_years", 3)),
        "bars": card_bars(app, row, "h"), "radar": radar(app, row, "h"),
    }
    # page_hitter_prediction: wOBA / wRC+ / wRAA, then the Bayesian block inside it
    if "wOBA" in row.index and not _isnan(row.get("wOBA")):
        woba_avg = 0.320
        m = {
            "woba": f"{row['wOBA']:.3f}", "woba_d": f"{row['wOBA'] - woba_avg:+.3f}",
            "wrc": f"{int(row['wRC+'])}", "wrc_d": f"{int(row['wRC+']) - 100:+d}",
            "wraa": f"{row['wRAA']:+.1f}", "wraa_pos": bool(row["wRAA"] > 0),
        }
        if "bayes_OPS" in row.index and not _isnan(row.get("bayes_OPS")):
            b_ops, m_ops = float(row["bayes_OPS"]), float(row["OPS"])
            m["bayes"] = {
                "v": f"{b_ops:.3f}", "d": f"{b_ops - m_ops:+.3f}", "marcel": f"{m_ops:.3f}",
                "c": b_ops, "ci": _ci(row, "OPS"), "method": _method_kind(str(row.get("method", ""))),
            }
        elif "stan_wOBA" in row.index and not _isnan(row.get("stan_wOBA")):
            delta_w = float(row.get("stan_delta", row.get("stan_delta_wOBA", 0)))
            if abs(delta_w) > 0.0001:
                m["stan"] = f"wOBA: Marcel {row['wOBA']:.3f} → Stan **{row['stan_wOBA']:.3f}** ({delta_w:+.3f})"
        rec["m"] = m
    return rec


def pitcher_record(app, row) -> dict:
    rec = {
        "p": row["player"], "fz": app._fuzzy(row["player"]), "team": row["team"],
        "dy": int(row.get("data_years", 3)),
        "bars": card_bars(app, row, "p"), "radar": radar(app, row, "p"),
    }
    m = {}
    has_fip = "FIP" in row.index and not _isnan(row.get("FIP"))
    has_k_pct = "K_pct" in row.index and not _isnan(row.get("K_pct"))
    fip_avg, k_pct_avg, bb_pct_avg = 3.80, 18.0, 8.0
    if has_fip:
        m["fip"] = [f"{row['FIP']:.2f}", f"{row['FIP'] - fip_avg:+.2f}"]
    if has_k_pct:
        m["k"] = [f"{row['K_pct']:.1f}%", f"{row['K_pct'] - k_pct_avg:+.1f}%"]
        m["bb"] = [f"{row['BB_pct']:.1f}%", f"{row['BB_pct'] - bb_pct_avg:+.1f}%"]
        m["kbb"] = [f"{row['K_BB_pct']:.1f}%", f"{row['K_BB_pct'] - (k_pct_avg - bb_pct_avg):+.1f}%"]
    if "K9" in row.index and not _isnan(row.get("K9")):
        k9_avg, bb9_avg, hr9_avg = 7.5, 3.2, 1.0
        m["k9"] = [f"{row['K9']:.2f}", f"{row['K9'] - k9_avg:+.2f}"]
        m["bb9"] = [f"{row['BB9']:.2f}", f"{row['BB9'] - bb9_avg:+.2f}"]
        m["hr9"] = [f"{row['HR9']:.2f}", f"{row['HR9'] - hr9_avg:+.2f}"]
    if "bayes_ERA" in row.index and not _isnan(row.get("bayes_ERA")):
        b_era, m_era = float(row["bayes_ERA"]), float(row["ERA"])
        m["bayes"] = {
            "v": f"{b_era:.2f}", "d": f"{b_era - m_era:+.2f}", "marcel": f"{m_era:.2f}",
            "c": b_era, "ci": _ci(row, "ERA"), "method": _method_kind(str(row.get("method", ""))),
        }
    elif "stan_ERA" in row.index and not _isnan(row.get("stan_ERA")):
        delta_e = float(row.get("stan_delta", row.get("stan_delta_ERA", 0)))
        if abs(delta_e) > 0.0001:
            m["stan"] = f"ERA: Marcel {row['ERA']:.2f} → Stan **{row['stan_ERA']:.2f}** ({delta_e:+.2f})"
    rec["m"] = m
    return rec


def table_rows(df) -> dict:
    return {"cols": [str(c) for c in df.columns], "rows": [[str(v) for v in r] for r in df.itertuples(index=False)]}


# --- texts -------------------------------------------------------------------------

_MD_HINT = re.compile(r"\*\*|\[[^\]]+\]\(|^\s*[-\d]+[.)]?\s|```|\n|`", re.M)


def texts() -> dict:
    """TEXTS for both languages; strings that use Markdown also as HTML (st.markdown
    renders them)."""
    import markdown
    from translations import TEAM_NAME_EN, TEXTS
    out = {"t": {}, "h": {}, "team_en": TEAM_NAME_EN}
    for code in LANGS:
        out["t"][code] = dict(TEXTS[code])
        h = {}
        for k, v in TEXTS[code].items():
            if isinstance(v, str) and _MD_HINT.search(v):
                html = markdown.markdown(v, extensions=["fenced_code", "tables", "nl2br", "sane_lists"])
                if html.startswith("<p>") and html.endswith("</p>") and html.count("<p>") == 1:
                    html = html[3:-4]
                h[k] = html
        out["h"][code] = h
    return out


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
    hitters = [hitter_record(app, row) for _, row in mh.iterrows()]
    pitchers = [pitcher_record(app, row) for _, row in mp.iterrows()]

    def idx(df, base):
        return [int(i) for i in df.index]

    out: dict = {
        "meta": {"data_end_year": int(app.DATA_END_YEAR), "target_year": int(app.TARGET_YEAR)},
        "teams": {
            "order": app.TEAMS, "central": app.CENTRAL_TEAMS, "pacific": app.PACIFIC_TEAMS,
            "color": app.NPB_TEAM_COLORS, "glow": app.NPB_TEAM_GLOW,
        },
        "quick": {"h": app.QUICK_HITTERS, "p": app.QUICK_PITCHERS},
        "variant": [list(map(chr, app._VARIANT_MAP.keys())), [chr(v) for v in app._VARIANT_MAP.values()]],
        "radar": {"h": radar_frame(app, "h"), "p": radar_frame(app, "p")},
        "hitters": hitters, "pitchers": pitchers,
    }

    # Top page
    top = {"h3": idx(app.top3_hitters(mh), mh), "p3": idx(app.top3_pitchers(mp), mp),
           "r3": idx(app.top3_relievers(mp), mp), "team": {}}
    missing = app._get_missing_players(data)
    for team in app.TEAMS:
        th, tp = app.team_hitters_of(mh, team), app.team_pitchers_of(mp, team)
        entry = {"missing": missing.get(team, []), "h_legend": bool("data_years" in th.columns and (th["data_years"] <= 2).any()),
                 "p_legend": bool("data_years" in tp.columns and (tp["data_years"] <= 2).any())}
        for code in LANGS:
            with lang(app, code):
                entry["h_" + code] = table_rows(app.team_hitter_table(th)) if not th.empty else None
                entry["p_" + code] = table_rows(app.team_pitcher_table(tp)) if not tp.empty else None
        top["team"][team] = entry
    out["top"] = top

    # Rankings: every sort key, top 50 (the slider's maximum); the site shows the first N.
    rank = {"h": {"labels": {}, "lists": {}}, "p": {"labels": {}, "lists": {}, "rel": {}}}
    for code in LANGS:
        with lang(app, code):
            rank["h"]["labels"][code] = list(app.hitter_sort_labels(mh).items())
            rank["p"]["labels"][code] = list(app.pitcher_sort_labels(mp).items())
    for _, col in rank["h"]["labels"]["ja"]:
        df = app.hitter_ranking(mh, col, 50)
        fmt = app.HITTER_RANK_FMT.get(col, ".3f")
        rank["h"]["lists"][col] = [[_lookup(mh, r), f"{r[col]:{fmt}}"] for _, r in df.iterrows()]
    for _, col in rank["p"]["labels"]["ja"]:
        fmt = app.PITCHER_RANK_FMT.get(col, ".2f")
        for key, rel in (("lists", False), ("rel", True)):
            df = app.pitcher_ranking(mp, col, 50, relievers=rel)
            rank["p"][key][col] = [[_lookup(mp, r), f"{r[col]:{fmt}}"] for _, r in df.iterrows()]
    out["rank"] = rank

    # Standings page
    st26 = app._build_2026_standings(data, missing)
    if st26.empty:
        raise RuntimeError("standings could not be built")
    stand = {"missing_count": {}, "lg": {}}
    for league in ("CL", "PL"):
        lg = st26[st26["league"] == league].sort_values("pred_WPCT", ascending=False).reset_index(drop=True)
        stand["lg"][league] = [{
            "team": r["team"], "W": f"{r['pred_W']:.0f}", "L": f"{r['pred_L']:.0f}",
            "wpct": f"{r['pred_WPCT']:.3f}", "rs": f"{r['pred_RS']:.0f}", "ra": f"{r['pred_RA']:.0f}",
            "mc": int(r.get("missing_count", 0)), "w": float(r["pred_W"]),
        } for _, r in lg.iterrows()]
    sim = data["team_sim"]
    stand["sim"] = {}
    simp = {}
    for league in ("CL", "PL"):
        mc_lg = sim[sim["league"] == league].sort_values("p_pennant", ascending=False).reset_index(drop=True)
        stand["sim"][league] = {}
        simp[league] = {"fan": [{
            "team": r["team"], "lo95": float(r["wins_95ci_lo"]), "hi95": float(r["wins_95ci_hi"]),
            "lo80": float(r["wins_80ci_lo"]), "hi80": float(r["wins_80ci_hi"]),
            "med": float(r["median_wins"]), "med_txt": f"{r['median_wins']:.0f}", "med_hover": f"{r['median_wins']:.1f}",
            "ci95": f"{r['wins_95ci_lo']:.0f}–{r['wins_95ci_hi']:.0f}", "ci80": f"{r['wins_80ci_lo']:.0f}–{r['wins_80ci_hi']:.0f}",
        } for _, r in mc_lg.iterrows()]}
        for code in LANGS:
            with lang(app, code):
                stand["sim"][league][code] = table_rows(app.standings_sim_table(mc_lg))
                simp[league][code] = table_rows(app.sim_prob_table(mc_lg))
    out["standings"] = stand
    out["sim"] = simp

    # Past seasons (standings page, lower half)
    pyth = data["pythagorean"]
    years = sorted(int(y) for y in pyth["year"].unique())
    hist = {}
    for year in years:
        df, has_marcel = app.historical_year(data, year)
        y = {"has_marcel": bool(has_marcel)}
        for league in ("CL", "PL"):
            lg = df[df["league"] == league].sort_values("actual_WPCT", ascending=False).reset_index(drop=True)
            rows = []
            for _, r in lg.iterrows():
                if has_marcel and not _isnan(r["pred_W"]):
                    diff = r["W"] - r["pred_W"]
                    kind, pv = "marcel", f"{r['pred_W']:.1f}"
                else:
                    diff = -r["diff_W_npb"]
                    kind, pv = "pyth", f"{r['pyth_W_npb']:.1f}"
                rows.append({"team": r["team"], "W": int(r["W"]), "L": int(r["L"]), "wpct": f"{r['actual_WPCT']:.3f}",
                             "kind": kind, "pv": pv, "diff": f"{diff:+.1f}", "pos": bool(diff >= 0),
                             "bar_pred": num(r["pred_W"]) if has_marcel else float(r["pyth_W_npb"])})
            y[league] = rows
        hist[str(year)] = y
    out["hist"] = {"years": years, "by_year": hist}

    # Team win% page (page_team_wpct): the app's slider runs 2015..DATA_END_YEAR
    wp = {}
    for team in app.TEAMS:
        for year in range(2015, int(app.DATA_END_YEAR) + 1):
            mask = pyth["team"].str.contains(app._norm(team), na=False) & (pyth["year"] == year)
            matched = pyth[mask]
            if matched.empty:
                continue
            r = matched.iloc[0]
            wp[f"{team}|{year}"] = {
                "actual": f"{r['actual_WPCT']:.3f}", "pyth": f"{r['pyth_WPCT_npb']:.3f}",
                "W": int(r["W"]), "L": int(r["L"]), "pw": f"{r['pyth_W_npb']:.1f}",
                "diff": f"{-r['diff_W_npb']:+.1f}", "good": bool(r["diff_W_npb"] <= 0),
                "RS": num(r["RS"]), "RA": num(r["RA"]),
            }
    out["wpct"] = {"years": [2015, int(app.DATA_END_YEAR)], "cards": wp}

    # Foreign players
    fh, fp = data["foreign_hitters"], data["foreign_pitchers"]
    out["foreign"] = {
        "h": [{"p": r["player"], "team": r["team"], "origin": str(r.get("origin_league", "")),
               "prev": f"{r.get('prev_wOBA', 0):.3f}", "v": f"{r['bayes_OPS']:.3f}", "c": float(r["bayes_OPS"]),
               "ci": _ci(r, "OPS")} for _, r in fh.iterrows()],
        "p": [{"p": r["player"], "team": r["team"], "origin": str(r.get("origin_league", "")),
               "prev": f"{r.get('prev_ERA', 0):.2f}", "v": f"{r['bayes_ERA']:.2f}", "c": float(r["bayes_ERA"]),
               "ci": _ci(r, "ERA")} for _, r in fp.iterrows()],
        "teams": sorted(set(fh["team"].unique()) | set(fp["team"].unique())),
    }

    out["i18n"] = texts()
    return out


def _lookup(df, row) -> int:
    """Index of a ranking row in the full table (rankings reset their index)."""
    hit = df[(df["player"] == row["player"]) & (df["team"] == row["team"])]
    if len(hit) != 1:
        raise RuntimeError(f"ambiguous player {row['player']} {row['team']}")
    return int(hit.index[0])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    out = build()
    path = Path(a.out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":"), allow_nan=False), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1024:.0f} KB): season {out['meta']['target_year']}, "
          f"{len(out['hitters'])} batters, {len(out['pitchers'])} pitchers")
    return 0


if __name__ == "__main__":
    sys.exit(main())
