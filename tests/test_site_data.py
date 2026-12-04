"""The static site's data (site_build/build.py) equals what the Streamlit app shows.

The build imports streamlit_app with NPB_APP_BASE_URL = this checkout, so both
read the same files; these tests compare the exported JSON with the app's own
functions and, for the tables, with the app rendered by Streamlit's AppTest.
Offline: nothing is fetched.
"""
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

pytest.importorskip("streamlit")
pytest.importorskip("plotly")
pytest.importorskip("markdown")

from site_build import build as B  # noqa: E402


@pytest.fixture(scope="module")
def app():
    return B.load_app()


@pytest.fixture(scope="module")
def out(app):
    return B.build(app)


@pytest.fixture(scope="module")
def frames(app):
    data = app.load_all()
    mh = app._ensure_hitter_saber(data["marcel_hitters"], data).reset_index(drop=True)
    mp = app._ensure_pitcher_saber(data["marcel_pitchers"]).reset_index(drop=True)
    return data, mh, mp


def _apptest(**state):
    from streamlit.testing.v1 import AppTest
    assert os.environ["NPB_APP_BASE_URL"].startswith("file:")
    at = AppTest.from_file(str(ROOT / "streamlit_app.py"), default_timeout=120)
    for k, v in state.items():
        at.session_state[k] = v
    at.run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def _df_rows(df):
    return {"cols": [str(c) for c in df.columns], "rows": [[str(v) for v in r] for r in df.itertuples(index=False)]}


def test_season_is_the_apps(app, out):
    import config
    years = config.displayed_years(lambda n: (ROOT / "data" / "projections" / n).exists())
    assert (out["meta"]["data_end_year"], out["meta"]["target_year"]) == years == (app.DATA_END_YEAR, app.TARGET_YEAR)


def test_players_are_the_apps_rows(app, out, frames):
    _, mh, mp = frames
    assert len(out["hitters"]) == len(mh) > 100 and len(out["pitchers"]) == len(mp) > 100
    for recs, df in ((out["hitters"], mh), (out["pitchers"], mp)):
        for rec, (_, row) in zip(recs, df.iterrows()):
            assert (rec["p"], rec["team"], rec["dy"]) == (row["player"], row["team"], int(row["data_years"]))
            assert rec["fz"] == app._fuzzy(row["player"])
    # hitter metrics = the hitter page's numbers
    for rec, (_, row) in zip(out["hitters"], mh.iterrows()):
        m = rec["m"]
        assert m["woba"] == f"{row['wOBA']:.3f}" and m["wrc"] == f"{int(row['wRC+'])}" and m["wraa"] == f"{row['wRAA']:+.1f}"
        if "bayes" in m:
            assert m["bayes"]["v"] == f"{row['bayes_OPS']:.3f}"
            if m["bayes"]["ci"]:
                assert m["bayes"]["ci"] == [row["bayes_OPS_lo95"], row["bayes_OPS_lo80"], row["bayes_OPS_hi80"], row["bayes_OPS_hi95"]]
    for rec, (_, row) in zip(out["pitchers"], mp.iterrows()):
        if "fip" in rec["m"]:
            assert rec["m"]["fip"][0] == f"{row['FIP']:.2f}"
        if "bayes" in rec["m"]:
            assert rec["m"]["bayes"]["v"] == f"{row['bayes_ERA']:.2f}"


def test_cards_and_radar_equal_the_apps(app, out, frames):
    _, mh, mp = frames
    for kind, recs, df, card, rad in (("h", out["hitters"], mh, app.render_hitter_card, app.render_radar_chart),
                                       ("p", out["pitchers"], mp, app.render_pitcher_card, app.render_pitcher_radar_chart)):
        for i in list(range(0, len(df), max(1, len(df) // 15))) + [len(df) - 1]:
            row, rec = df.iloc[i], recs[i]
            for code, col in (("ja", 0), ("en", 1)):
                with B.lang(app, code):
                    html = card(row)
                bars = B.parse_card_bars(html)
                assert [[b["label"], b["pct"], b["avg"], b["disp"], b["color"]] for b in bars] == \
                    [[b[col], b[2], b[3], b[4], b[5]] for b in rec["bars"]]
                for b in rec["bars"]:  # the parser really read the card: every value appears in it
                    assert f">{b[4]}</span>" in html and f"width:{b[2]}%" in html
            fig = rad(row, title=row["player"], color="#00e5ff")
            assert rec["radar"] == [round(float(v), 4) for v in list(fig.data[1].r)[:-1]]
            assert out["radar"][kind]["avg"] == [round(float(v), 4) for v in list(fig.data[0].r)[:-1]]
    first = out["hitters"][0]
    assert [b[1] for b in first["bars"]][:5] == ["HR", "AVG", "OBP", "SLG", "OPS"]
    n_bars = len(out["hitters"][0]["bars"])
    assert n_bars == 7, n_bars  # HR AVG OBP SLG OPS wOBA wRC+


def test_radar_wrc_plus_axis_uses_the_players_value(out, frames):
    """The radar read row['wRC_plus'] (no such column) and drew every batter at
    100; fixed 2026-12-04 to read 'wRC+'."""
    _, mh, _ = frames
    vals = {rec["radar"][5] for rec in out["hitters"]}
    assert len(vals) > 10
    i = int(mh["wRC+"].idxmax())
    assert out["hitters"][i]["radar"][5] == max(0.0, min(100.0, (mh.loc[i, "wRC+"] - 60.0)))


def test_rankings_equal_the_apps(app, out, frames):
    _, mh, mp = frames
    for _, col in out["rank"]["h"]["labels"]["ja"]:
        df = app.hitter_ranking(mh, col, 50)
        got = out["rank"]["h"]["lists"][col]
        assert [out["hitters"][i]["p"] for i, _ in got] == df["player"].tolist()
        assert [v for _, v in got] == [f"{x:{app.HITTER_RANK_FMT[col]}}" for x in df[col]]
    for _, col in out["rank"]["p"]["labels"]["ja"]:
        for key, rel in (("lists", False), ("rel", True)):
            df = app.pitcher_ranking(mp, col, 50, relievers=rel)
            assert [out["pitchers"][i]["p"] for i, _ in out["rank"]["p"][key][col]] == df["player"].tolist()
    with B.lang(app, "en"):
        assert out["rank"]["h"]["labels"]["en"] == list(app.hitter_sort_labels(mh).items())


def test_top_page(app, out, frames):
    _, mh, mp = frames
    assert out["top"]["h3"] == [int(i) for i in app.top3_hitters(mh).index]
    assert out["top"]["p3"] == [int(i) for i in app.top3_pitchers(mp).index]
    assert out["top"]["r3"] == [int(i) for i in app.top3_relievers(mp).index]
    # team tables as Streamlit renders them, both languages (English raised KeyError before 2026-12-04)
    for lang, code in (("日本語", "ja"), ("English", "en")):
        for team in ("阪神", "西武"):
            at = _apptest(lang=lang, selected_team=team)
            dfs = [d.value for d in at.dataframe]
            assert _df_rows(dfs[0]) == out["top"]["team"][team]["h_" + code]
            assert _df_rows(dfs[1]) == out["top"]["team"][team]["p_" + code]


def test_standings_and_simulation(app, out, frames):
    data, _, _ = frames
    st26 = app._build_2026_standings(data, app._get_missing_players(data))
    for lg in ("CL", "PL"):
        exp = st26[st26["league"] == lg].sort_values("pred_WPCT", ascending=False)
        got = out["standings"]["lg"][lg]
        assert [r["team"] for r in got] == exp["team"].tolist()
        assert [r["w"] for r in got] == pytest.approx(exp["pred_W"].tolist(), abs=0)
        assert [r["W"] for r in got] == [f"{x:.0f}" for x in exp["pred_W"]]
    at = _apptest(lang="日本語", page_key="page_standings")
    assert [_df_rows(d.value) for d in at.dataframe] == [out["standings"]["sim"][lg]["ja"] for lg in ("CL", "PL")]
    at = _apptest(lang="English", page_key="page_team_sim")
    assert [_df_rows(d.value) for d in at.dataframe] == [out["sim"][lg]["en"] for lg in ("CL", "PL")]


def test_history_and_team_wpct(app, out, frames):
    data, _, _ = frames
    for year in out["hist"]["years"]:
        df, has_marcel = app.historical_year(data, year)
        y = out["hist"]["by_year"][str(year)]
        assert y["has_marcel"] == has_marcel
        for lg in ("CL", "PL"):
            exp = df[df["league"] == lg].sort_values("actual_WPCT", ascending=False)
            assert [r["team"] for r in y[lg]] == exp["team"].tolist()
            assert [r["W"] for r in y[lg]] == exp["W"].astype(int).tolist()
    assert out["hist"]["by_year"]["2015"]["has_marcel"] is False and out["hist"]["by_year"]["2018"]["has_marcel"] is True
    assert out["wpct"]["years"] == [2015, app.DATA_END_YEAR]
    pyth = data["pythagorean"]
    r = pyth[(pyth["team"] == "西武") & (pyth["year"] == 2018)].iloc[0]
    c = out["wpct"]["cards"]["西武|2018"]
    assert (c["actual"], c["W"], c["L"], c["pw"]) == (f"{r['actual_WPCT']:.3f}", int(r["W"]), int(r["L"]), f"{r['pyth_W_npb']:.1f}")


def test_foreign_and_missing(app, out, frames):
    data, _, _ = frames
    fh = data["foreign_hitters"]
    assert [r["p"] for r in out["foreign"]["h"]] == fh["player"].tolist()
    assert [r["v"] for r in out["foreign"]["h"]] == [f"{x:.3f}" for x in fh["bayes_OPS"]]
    missing = app._get_missing_players(data)
    assert {k: v["missing"] for k, v in out["top"]["team"].items()} == {k: missing.get(k, []) for k in app.TEAMS}


def test_texts_cover_both_languages(out):
    from translations import TEXTS
    assert out["i18n"]["t"]["ja"] == TEXTS["ja"] and out["i18n"]["t"]["en"] == TEXTS["en"]
    assert "<strong>" in out["i18n"]["h"]["ja"]["top_warning"]
    assert 'href="https://npb.jp"' in out["i18n"]["h"]["en"]["data_source"]
