"""2026 年の選手予測の最終採点。決まりは data/backtest/2026_player_final_prereg.md。

    python research/player_2026/score_players.py --hitters H.html --pitchers P.html \
        --prev-hitters H25.html --prev-pitchers P25.html --standings research/team_2026/standings_2026.csv \
        --meta fetch.json

HTML は baseball-data.com のページをそのまま保存したもの（リポジトリの外に置く）。出力は集計値だけで、選手名は書かない。
出典: baseball-data.com（プロ野球データFreak）
"""
import argparse
import hashlib
import io
import json
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from fetch_npb_data import HITTER_COLS, PITCHER_COLS, clean_columns  # noqa: E402
from roster_current import _fuzzy  # noqa: E402

PROJ = ROOT / "data" / "projections"
OUT = Path(__file__).with_name("score_players_2026.json")
STANDINGS_MD5 = "591443f685a007eb096090208089e634"
FROZEN = {"bayes_hitters_2026.csv": "3bae254ff3311c62e139cca642e015ae", "bayes_pitchers_2026.csv": "84c5fb1ee249bfc14bc691f0e8e234f2", "marcel_hitters_2026.csv": "c8546a1297856ce52d3ea95c0ec641fa", "marcel_pitchers_2026.csv": "a92f4086e3b30e53ef20789f8dc1ae51",
          "foreign_hitters_2026.csv": "f5d972c1deea3dc1bdb3a5c3a6a76cbd", "foreign_pitchers_2026.csv": "1c9024f289c8c3073a6f297a19bc05dc"}
POSTERIORS_MD5 = "622808a102a558d3264048ff5aba03db"
TEAMS = {"阪神", "DeNA", "巨人", "中日", "広島", "ヤクルト", "ソフトバンク", "日本ハム", "オリックス", "楽天", "西武", "ロッテ"}
ROLE = {"hitter": dict(stat="OPS", pt="PA", least=100, more=300, floor=0.6619, cols=HITTER_COLS, scale=2.33),
        "pitcher": dict(stat="ERA", pt="IP", least=30, more=100, floor=2.7317, cols=PITCHER_COLS, scale=1.0)}
Z = {80: 1.2815515655446004, 95: 1.959963984540054}
KATAKANA = re.compile(r"^[ァ-ヶー・．.＝=A-Za-zＡ-Ｚａ-ｚ]+$")


def key(name):
    """突き合わせの名前。NFKC は互換文字（伊藤大海の「海」が 2025 年の表だけ U+FA45）を普通の字に直す。"""
    return _fuzzy(unicodedata.normalize("NFKC", str(name)))


def must(ok, why):
    if not ok:
        raise SystemExit(f"停止: {why}")


def innings(v):
    """実績の投球回は NPB 表記（10.2 = 10 回 2/3）。予測の IP には使わない。"""
    whole = int(v)
    third = round((v - whole) * 10)
    if third > 2:
        raise SystemExit(f"NPB 表記でない投球回: {v}")
    return whole + third / 3


def table(path, role):
    """保存したページ → 数字の表。"""
    c = ROLE[role]
    d = clean_columns(max(pd.read_html(io.BytesIO(Path(path).read_bytes()), encoding="utf-8"), key=len)).rename(columns=c["cols"])
    d = d[d["team"].isin(TEAMS)].copy()                      # 途中の見出し行を落とす
    for k in set(d.columns) - {"player", "team"}:
        d[k] = pd.to_numeric(d[k], errors="coerce")
    d["key"] = d["player"].map(key)
    d["n"] = d[c["pt"]].map(innings) if role == "pitcher" else d["PA"].astype(float)
    return d


def gate(h, p, standings):
    """シーズンが終わった、全員分の表か。1 つでも外れたら止める。"""
    bad = []
    for name, d in (("hitters", h), ("pitchers", p)):
        if set(d["team"]) != TEAMS:
            bad.append(f"{name}: 12 球団そろっていない")
        if d["G"].max() > 143:
            bad.append(f"{name}: 最多出場 {d['G'].max()}")
    if h["G"].max() != 143:
        bad.append(f"打者の最多出場が 143 でない: {h['G'].max()}")
    s = pd.read_csv(standings, encoding="utf-8-sig").set_index("team")
    for k in ("W", "L"):
        got = p.groupby("team")[k].sum()
        for t in TEAMS:
            if got.get(t) != s.loc[t, k]:
                bad.append(f"{t}: 投手の{k}の合計 {got.get(t)}、順位表 {s.loc[t, k]}")
    # 打者の表には投手の打席が入っていない（2023-2025 年：本塁打の差 1〜2 本、打席の比 .973）
    if not 0 <= p["HRA"].sum() - h["HR"].sum() <= 5:
        bad.append(f"本塁打 打者 {h['HR'].sum():.0f}、投手 {p['HRA'].sum():.0f}")
    if not 0.968 <= h["PA"].sum() / p["BF"].sum() <= 0.978:
        bad.append(f"打席 打者 {h['PA'].sum():.0f}、投手 {p['BF'].sum():.0f}")
    return bad


def mean_ci(d, level):
    d = np.asarray(d, float)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
    q = stats.t.ppf(0.5 + level / 2, len(d) - 1) * se
    return [float(m - q), float(m + q)]


def paired(a, b):
    """|予測 a の外れ| − |予測 b の外れ|。負なら a のほうが小さい。"""
    d = np.asarray(a, float) - np.asarray(b, float)
    if len(d) < 3 or d.std() == 0:
        return {"n": len(d)}
    up, down = int((d > 1e-9).sum()), int((d < -1e-9).sum())
    return {"n": len(d), "mean": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))), "t": float(stats.ttest_1samp(d, 0).statistic), "p": float(stats.ttest_1samp(d, 0).pvalue),
            "ci95": mean_ci(d, 0.95), "ci975": mean_ci(d, 0.975), "worse": up, "better": down, "same": len(d) - up - down,
            "sign_p": float(stats.binomtest(down, up + down).pvalue) if up + down else None}


def cover(y, lo, hi, nominal):
    ok = lo.notna() & hi.notna()
    k, n = int(((y >= lo) & (y <= hi))[ok].sum()), int(ok.sum())
    if not n:
        return {"n": 0}
    a, b = (int(v) for v in stats.binom.ppf([0.025, 0.975], n, nominal))
    return {"n": n, "k": k, "share": k / n, "accept": [a, b], "read": "広すぎる" if k > b else "狭すぎる" if k < a else "ずれを検出できない"}


def read(ci):
    return "Marcel より良い" if ci[1] < 0 else "Marcel より悪い" if ci[0] > 0 else "区別できない"


def new_sigma(role, pt, post):
    """PR #2 の σ（出場機会の関数）。係数は posteriors.json のまま。"""
    m = post[f"jpn_{role}"]["sigma_model"]
    return ROLE[role]["scale"] * m["sigma_base"] * np.exp(m["gamma"] * (np.log(np.maximum(pt, m["pt_floor"])) - m["log_mean"]) / m["log_sd"])


def block(d, st):
    """1 つの集まりの MAE・差・被覆。"""
    if not len(d):
        return {"n": 0}
    y, r = d["y"], {"n": len(d)}
    r["mae"] = {k: float((d[k] - y).abs().mean()) for k in ("bayes", "marcel", "const")}
    r["bias"] = {k: float((d[k] - y).mean()) for k in ("bayes", "marcel")}
    r["bayes_minus_marcel"] = paired((d["bayes"] - y).abs(), (d["marcel"] - y).abs())
    r["bayes_minus_const"] = paired((d["bayes"] - y).abs(), (d["const"] - y).abs())
    q = d[d["prev"].notna()]
    r["prev"] = {"n": len(q), "mae": {k: float((q[k] - q["y"]).abs().mean()) for k in ("bayes", "marcel", "const", "prev")},
                 "bayes_minus_prev": paired((q["bayes"] - q["y"]).abs(), (q["prev"] - q["y"]).abs())} if len(q) else {"n": 0}
    r["coverage"] = {f"{s}{lv}": cover(y, d[f"{s}lo{lv}"], d[f"{s}hi{lv}"], lv / 100) for s in ("frozen_", "sigma_model_") for lv in (80, 95)}
    return r


def role_score(role, now, prev, post):
    c = ROLE[role]
    st, f = c["stat"], pd.read_csv(PROJ / f"bayes_{role}s_2026.csv", encoding="utf-8-sig")
    f["key"] = f["player"].map(key)
    must(f["key"].is_unique, "予測に同じ名前が 2 つある")
    g = pd.DataFrame({"key": f["key"], "team_p": f["team"], "method": f["method"], "bayes": f[f"bayes_{st}"], "marcel": f[f"marcel_{st}"], "pt": f[c["pt"]].astype(float)})
    s = new_sigma(role, g["pt"], post)
    for lv in (80, 95):
        g[f"frozen_lo{lv}"], g[f"frozen_hi{lv}"] = f[f"bayes_{st}_lo{lv}"], f[f"bayes_{st}_hi{lv}"]
        own = f[f"bayes_{st}_lo{lv}"].notna()
        g[f"sigma_model_lo{lv}"], g[f"sigma_model_hi{lv}"] = (g["bayes"] - Z[lv] * s).where(own), (g["bayes"] + Z[lv] * s).where(own)
    twice = now["key"].duplicated(keep=False)
    pq = prev[~prev["key"].duplicated(keep=False)].set_index("key")[st]
    fit = now[(now["n"] >= c["least"]) & now[st].notna()]
    # 年平均の床は 2025 年の表から作り直し、登録した値と一致するかを確かめる
    fl = float(prev.loc[prev["n"] >= c["least"], st].mean())
    must(abs(fl - c["floor"]) < 5e-5, f"2025 年の床 {fl}")

    def join(a):
        m = g.merge(a[["key", "team", "n", st]], on="key").rename(columns={st: "y"})
        m["const"], m["prev"] = fl, m["key"].map(pq)
        return m
    main = join(fit[~twice.loc[fit.index]])
    # 2 行ある名前だけ、予測と同じ球団の行を足す（下限はその 1 行の PA / IP で見る）
    by_team = pd.concat([main, join(fit[twice.loc[fit.index]].merge(g[["key", "team_p"]].rename(columns={"team_p": "team"}), on=["key", "team"]))])
    foreign_name = main["key"].map(lambda k: bool(KATAKANA.match(k)))
    out = {"all": block(main, st), "slices": {
        f"{c['pt']} {c['least']}-{c['more'] - 1}": block(main[main["n"] < c["more"]], st), f"{c['pt']} {c['more']}+": block(main[main["n"] >= c["more"]], st),
        "補正あり": block(main[main["method"] != "marcel_only"], st), "補正なし（Marcel のまま）": block(main[main["method"] == "marcel_only"], st),
        "登録名が漢字・かな": block(main[~foreign_name], st), "登録名がカタカナ・英字": block(main[foreign_name], st)}}
    d = out["all"]["bayes_minus_marcel"]
    out["reading"] = read(d["ci975"])
    out["sensitivity_two_rows_by_team"] = {k: v for k, v in block(by_team, st).items() if k in ("n", "mae", "bayes_minus_marcel")}
    same = main[main["team"] == main["team_p"]]
    out["sensitivity_same_team_only"] = {k: v for k, v in block(same, st).items() if k in ("n", "mae", "bayes_minus_marcel")}
    known = set(g["key"])
    fo = pd.read_csv(PROJ / f"foreign_{role}s_2026.csv")
    fo["key"] = fo["player"].map(key)
    once = fit[~twice.loc[fit.index]]
    out["counts"] = {"rows": len(now), "qualified_rows": len(fit), "qualified_dropped_two_rows": int(twice.loc[fit.index].sum()), "names_with_two_rows": int(now.loc[twice, "key"].nunique()),
                     "scored": len(main), "qualified_not_forecast": int((~once["key"].isin(known)).sum()), "of_which_first_year_foreign": int(once["key"].isin(set(fo["key"]) - known).sum()),
                     "forecast": len(g), "forecast_not_qualified": len(g) - len(main), "forecast_name_not_on_page": int((~g["key"].isin(set(now["key"]))).sum()), "no_2025_value": int(main["prev"].isna().sum())}
    # 来日 1 年目（別の予測ファイル。Marcel が無いので床とだけ比べる）
    m = fo.merge(once[["key", "team", "n", st]], on="key").rename(columns={st: "y"})
    out["first_year_foreign"] = {"forecast": len(fo), "n": len(m)}
    if len(m):
        e = (m[f"bayes_{st}"] - m["y"]).abs()
        out["first_year_foreign"].update(mae=float(e.mean()), mae_const=float((fl - m["y"]).abs().mean()), **{f"cover_{lv}": cover(m["y"], m[f"bayes_{st}_lo{lv}"], m[f"bayes_{st}_hi{lv}"], lv / 100) for lv in (80, 95)})
    # Marcel 残差の代理（README の 2025 年の行と同じ測り方）：Marcel 予測のまわりの区間
    mc = pd.read_csv(PROJ / f"marcel_{role}s_2026.csv", encoding="utf-8-sig")
    mc["key"] = mc["player"].map(key)
    mc = mc[~mc["key"].duplicated(keep=False)].merge(once[["key", "n", st]], on="key", suffixes=("_p", ""))
    pr, act = mc[f"{st}_p"].astype(float), mc[st].astype(float)
    ptc = mc[c["pt"]].astype(float)
    flat = c["scale"] * post[f"jpn_{role}"]["sigma_residual"]
    out["marcel_proxy_coverage"] = {f"{n}_{lv}": cover(act, pr - Z[lv] * sg, pr + Z[lv] * sg, lv / 100) for n, sg in (("flat", flat), ("sigma_model", new_sigma(role, ptc, post))) for lv in (80, 95)}
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("hitters", "pitchers", "prev-hitters", "prev-pitchers", "standings"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--meta", required=True)
    a = ap.parse_args()
    must(not OUT.exists(), f"{OUT.name} がもうある。採点は 1 回だけ")
    md5 = lambda p: hashlib.md5(p.read_bytes()).hexdigest()  # noqa: E731
    for n, m in FROZEN.items():
        must(md5(PROJ / n) == m, n)
    must(md5(ROOT / "data/bayes/posteriors.json") == POSTERIORS_MD5, "posteriors.json")
    must(md5(Path(a.standings)) == STANDINGS_MD5, "順位表")
    meta = json.loads(Path(a.meta).read_text(encoding="utf-8"))
    for k, p in (("hitters", a.hitters), ("pitchers", a.pitchers), ("prev_hitters", a.prev_hitters), ("prev_pitchers", a.prev_pitchers)):
        must(hashlib.sha256(Path(p).read_bytes()).hexdigest() == meta[k]["sha256"], k)
    if meta["hitters"]["sha256"] == meta["prev_hitters"]["sha256"] or meta["pitchers"]["sha256"] == meta["prev_pitchers"]["sha256"]:
        raise SystemExit("今年と前の年が同じページ")
    h, p, h0, p0 = table(a.hitters, "hitter"), table(a.pitchers, "pitcher"), table(a.prev_hitters, "hitter"), table(a.prev_pitchers, "pitcher")
    bad = gate(h, p, a.standings)
    if bad:
        raise SystemExit("関門で停止（採点していない）:\n" + "\n".join(bad))
    post = json.loads((ROOT / "data/bayes/posteriors.json").read_text(encoding="utf-8"))
    res = {"source": "baseball-data.com（プロ野球データFreak）", "pages": {k: {q: v[q] for q in ("url", "fetched_utc", "sha256")} for k, v in meta.items()}, "frozen_md5": FROZEN, "hitter": role_score("hitter", h, h0, post), "pitcher": role_score("pitcher", p, p0, post)}
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for r in ("hitter", "pitcher"):
        print(r, res[r]["all"]["n"], res[r]["all"]["mae"], res[r]["reading"])


if __name__ == "__main__":
    main()
