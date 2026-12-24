"""Where each team's 2026 forecast came from, in wins, for the site ("why this forecast?").

The frozen simulation turns a team's OPS and ERA into runs, and runs into wins. This splits the wins of the
frozen forecast, of the same calculation with its two mistakes corrected, and of the real season into batting, pitching and, for the real season, the rest (wins that the runs do not explain).

Two mistakes in the frozen calculation (both found after the season, both fixed in the code for the next forecast):
1. 31 rostered players were left out (audit/dropped_players.py).
2. PA and IP of foreign first-years were added on top of a team total that was already full (5,300 PA / 1,287 IP):
   up to 300 PA too many (more runs scored) or 240 IP too many (more runs allowed).

It is an explanation written after the season. It scores nothing and changes no forecast and no verdict.

    python research/team_2026/why.py            # writes why_2026.json next to this file
runs_2026.csv: runs scored and allowed per team, npb.jp team tables (tmb_c, tmb_p, tmp_c, tmp_p; 2026-12-24)."""
import json, os, sys
from pathlib import Path
os.environ["NPB_DATA_END_YEAR"] = "2025"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE / "audit")]
os.chdir(ROOT)
import pandas as pd
import dropped_players as D
import team_simulation as T

G, X = T.NPB_GAMES, T.NPB_PYTH_EXP
wins = lambda s, a: G * s ** X / (s ** X + a ** X)


def split(s, a):
    """Wins above an average team, from batting and from pitching (the mean of both orders, so they add up)."""
    return ((wins(s, 1) - G / 2 + wins(s, a) - wins(1, a)) / 2, (wins(1, a) - G / 2 + wins(s, a) - wins(s, 1)) / 2)


def players(h, p, fh, fp, inside):
    """One row per player as the simulation counts them: PA or IP after scaling to the team total, foreign first-years with its fixed PA / IP."""
    h, p = T.normalize_pa(h, fh if inside else None), T.normalize_ip(p, fp if inside else None)
    bat = pd.concat([pd.DataFrame({"p": h.player, "team": h.team, "n": h.PA, "v": h.bayes_OPS.fillna(h.marcel_OPS)}),
                     pd.DataFrame({"p": fh.player, "team": fh.team, "n": fh.bayes_OPS.map(T.foreign_pa), "v": fh.bayes_OPS})])
    pit = pd.concat([pd.DataFrame({"p": p.player, "team": p.team, "n": p.IP, "v": p.bayes_ERA.fillna(p.marcel_ERA)}),
                     pd.DataFrame({"p": fp.player, "team": fp.team, "n": fp.bayes_ERA.map(T.foreign_ip), "v": fp.bayes_ERA})])
    bat["runs"], pit["runs"] = T.K_HIT * bat.v * bat.n, pit.v * pit.n / 9
    return bat, pit


def explain(h, p, fh, fp, inside):
    bat, pit = players(h, p, fh, fp, inside)
    s, a = bat.groupby("team").runs.sum(), pit.groupby("team").runs.sum()
    s, a = s / s.mean(), a / a.mean()
    out = {}
    for t in s.index:
        b, d = split(s[t], a[t])
        out[t] = {"rs": s[t], "ra": a[t], "bat": b, "pit": d}
    # what each player adds against an average player with the same playing time, in runs
    bat["gain"] = T.K_HIT * (bat.v - (bat.v * bat.n).sum() / bat.n.sum()) * bat.n
    pit["gain"] = ((pit.v * pit.n).sum() / pit.n.sum() - pit.v) * pit.n / 9
    return out, bat, pit


def main():
    h, p, fh, fp = T.load_bayes_hitters(), T.load_bayes_pitchers(), T.load_foreign_hitters(), T.load_foreign_pitchers()
    dh, dp = D.dropped("hitters").rename(columns={"OPS": "marcel_OPS"}), D.dropped("pitchers").rename(columns={"ERA": "marcel_ERA"})
    h2, p2 = pd.concat([h, dh]), pd.concat([p, dp])
    sims, back = {"frozen": D.run(h, p), "with31": D.run(h2, p2), "inside": D.run(h, p, True), "fixed": D.run(h2, p2, True)}, {q for d in (dh, dp) for q in d.player}
    frozen = pd.read_csv("data/projections/team_sim_2026.csv", encoding="utf-8-sig").set_index("team")
    if (sims["frozen"].median_wins - frozen.median_wins).abs().max() > 1e-9:
        raise SystemExit("the frozen forecast is not reproduced")
    (e1, bat, pit), (e2, _, _) = explain(h, p, fh, fp, False), explain(h2, p2, fh, fp, True)
    real = pd.read_csv(HERE / "runs_2026.csv").set_index("team").join(pd.read_csv(HERE / "standings_2026.csv").set_index("team")[["W", "rank"]])
    last = pd.read_csv("data/raw/npb_standings_2015_2025.csv", encoding="utf-8-sig").query("year == 2025").set_index("team")
    teams, base = {}, real.W.mean()
    for t in e1:
        r = lambda q: {k: round(float(v), 4) for k, v in q.items()}
        s, a = real.RS[t] / real.RS.mean(), real.RA[t] / real.RA.mean()
        b, d = split(s, a)
        who = []
        for k, tab in (("h", bat), ("p", pit)):
            q = tab[tab.team == t].sort_values("gain", ascending=False)
            for x in pd.concat([q.head(3), q.tail(1)]).itertuples():
                who.append({"k": k, "p": x.p.replace("\u3000", " "), "v": round(float(x.v), 3), "n": round(float(x.n)), "gain": round(float(x.gain), 1)})
        teams[t] = {"frozen": {**r(e1[t]), "med": float(sims["frozen"].median_wins[t]), "p1": float(sims["frozen"].p_pennant[t])},
                    "fixed": {**r(e2[t]), "med": float(sims["fixed"].median_wins[t]), "p1": float(sims["fixed"].p_pennant[t])},
                    "only": {"players": float(sims["with31"].median_wins[t]), "foreign": float(sims["inside"].median_wins[t])},
                    "extra": {"PA": int(fh.bayes_OPS[fh.team == t].map(T.foreign_pa).sum()), "IP": int(fp.bayes_ERA[fp.team == t].map(T.foreign_ip).sum()), "h": list(fh.player[fh.team == t]), "p": list(fp.player[fp.team == t])},
                    "real": {"RS": int(real.RS[t]), "RA": int(real.RA[t]), "rs": round(float(s), 4), "ra": round(float(a), 4), "bat": round(float(b), 4), "pit": round(float(d), 4),
                             "rest": round(float(real.W[t] - base - b - d), 4), "W": int(real.W[t]), "rank": int(real["rank"][t])},
                    "last": {"RS": int(last.RS[t]), "RA": int(last.RA[t]), "rs": round(float(last.RS[t] / last.RS.mean()), 4), "ra": round(float(last.RA[t] / last.RA.mean()), 4)},
                    "back": sorted(({"k": k, "p": q.replace("\u3000", " "), "n": round(float(v)), "v": float(z)} for k, d, c, e in (("h", dh, "PA", "marcel_OPS"), ("p", dp, "IP", "marcel_ERA"))
                                    for q, u, v, z in zip(d.player, d.team, d[c], d[e]) if u == t), key=lambda q: (q["k"], -q["n"])), "who": who}
        for k in ("frozen", "fixed"):
            gap = teams[t][k]["med"] - (G / 2 + teams[t][k]["bat"] + teams[t][k]["pit"])
            if abs(gap) > 0.5:
                raise SystemExit(f"{t} {k}: the parts miss the forecast by {gap:.2f}")
    return {"avg": G / 2, "avg_real": round(float(base), 4), "back_n": len(back), "pa": T.NPB_TARGET_PA, "ip": T.NPB_TARGET_IP, "teams": teams}


if __name__ == "__main__":
    out = main()
    (HERE / "why_2026.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for t, q in out["teams"].items():
        print(t, *(f"{k} {q[k]['bat']:+.1f} {q[k]['pit']:+.1f}" for k in ("frozen", "fixed", "real")), f"rest {q['real']['rest']:+.1f} W {q['real']['W']} med {q['frozen']['med']} {q['only']} {q['fixed']['med']} p1 {q['fixed']['p1']}  rs {q['frozen']['rs']:.3f} last {q['last']['rs']:.3f} real {q['real']['rs']:.3f}")
