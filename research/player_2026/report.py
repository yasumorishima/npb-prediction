"""The tables of data/backtest/2026_player_final_result.md, written from score_players_2026.json
(no number is typed by hand; tests/test_score_players.py compares them).
    python research/player_2026/report.py"""
import json
from pathlib import Path

ROLE = {"hitter": ("打者 OPS", 4), "pitcher": ("投手 ERA", 3)}
COVER = {"frozen_80": "凍結した区間 80%", "frozen_95": "凍結した区間 95%", "sigma_model_80": "新しい σ 80%", "sigma_model_95": "新しい σ 95%",
         "flat_80": "旧 σ 80%", "flat_95": "旧 σ 95%"}
f = lambda v, d: f"{v:.{d}f}"
s = lambda v, d: f"{v:+.{d}f}".replace("-", "−")
ci = lambda c, d: f"{s(c[0], d)} 〜 {s(c[1], d)}"


def row(*c):
    return "| " + " | ".join(str(x) for x in c) + " |"


def tables(r):
    out = ["### 主な比べ（bayes − Marcel の外れの差。マイナスなら bayes のほうが当たっている）", "",
           row("", "n", "bayes", "Marcel", "差（平均 ± 標準誤差）", "97.5% 区間", "読み", "t / p", "小さい / 大きい / 同じ", "符号検定 p"), row(*["---"] * 10)]
    for k, (name, d) in ROLE.items():
        a, q = r[k]["all"], r[k]["all"]["bayes_minus_marcel"]
        out.append(row(name, a["n"], f(a["mae"]["bayes"], d), f(a["mae"]["marcel"], d), f"{s(q['mean'], d + 1)} ± {f(q['se'], d + 1)}", ci(q["ci975"], d + 1), f"**{r[k]['reading']}**",
                       f"{s(q['t'], 2)} / {f(q['p'], 2)}", f"{q['better']} / {q['worse']} / {q['same']}", f(q["sign_p"], 2)))
    out += ["", "### 床との比べ（95% 区間・記述）", "", row("", "床", "n", "床の外れ", "bayes の外れ", "差", "95% 区間"), row(*["---"] * 7)]
    for k, (name, d) in ROLE.items():
        a = r[k]["all"]
        for t, n, m, b, q in (("全員に 2025 年の平均", a["n"], a["mae"]["const"], a["mae"]["bayes"], a["bayes_minus_const"]),
                              ("本人の 2025 年の値", a["prev"]["n"], a["prev"]["mae"]["prev"], a["prev"]["mae"]["bayes"], a["prev"]["bayes_minus_prev"])):
            out.append(row(name, t, n, f(m, d), f(b, d), s(q["mean"], d + 1), ci(q["ci95"], d + 1)))
    out += ["", "### 範囲に入った人数", "", row("", "区間", "入った / 人数", "割合", "合っていれば収まる人数", "読み"), row(*["---"] * 6)]
    for k, (name, d) in ROLE.items():
        for c in ("frozen_80", "frozen_95", "sigma_model_80", "sigma_model_95"):
            q = r[k]["all"]["coverage"][c]
            out.append(row(name, COVER[c], f"{q['k']} / {q['n']}", f(q["share"], 3), f"{q['accept'][0]}〜{q['accept'][1]}", q["read"]))
    out += ["", "### Marcel の予測値のまわりに置いた区間（代理・README の 2025 年の行と同じ測り方）", "", row("", "区間", "入った / 人数", "割合", "合っていれば収まる人数", "読み"), row(*["---"] * 6)]
    for k, (name, d) in ROLE.items():
        for c, q in r[k]["marcel_proxy_coverage"].items():
            out.append(row(name, COVER[c], f"{q['k']} / {q['n']}", f(q["share"], 3), f"{q['accept'][0]}〜{q['accept'][1]}", q["read"]))
    out += ["", "### 内訳（95% 区間・記述。動かなかった所も全部）", "", row("", "内訳", "n", "bayes", "Marcel", "平均の床", "差（bayes − Marcel）", "95% 区間", "凍結 80%", "新しい σ 80%", "予測の偏り（bayes）"), row(*["---"] * 11)]
    for k, (name, d) in ROLE.items():
        for t, a in r[k]["slices"].items():
            q, c = a["bayes_minus_marcel"], a["coverage"]
            hit = lambda x: f"{x['k']} / {x['n']}" if x["n"] else "区間なし"
            out.append(row(name, t, a["n"], f(a["mae"]["bayes"], d), f(a["mae"]["marcel"], d), f(a["mae"]["const"], d), s(q["mean"], d + 1) if "mean" in q else "同じ値", ci(q["ci95"], d + 1) if "ci95" in q else "—",
                           hit(c["frozen_80"]), hit(c["sigma_model_80"]), s(a["bias"]["bayes"], d)))
    out += ["", "### 感度・来日 1 年目・人数", "", row("", "2 行ある名前を足す", "同じ球団だけ", "来日 1 年目（外れ / 平均の床の外れ・80% に入った）"), row(*["---"] * 4)]
    for k, (name, d) in ROLE.items():
        g = lambda a: f"n {a['n']}、差 {s(a['bayes_minus_marcel']['mean'], d + 1)}（97.5% {ci(a['bayes_minus_marcel']['ci975'], d + 1)}）"
        y = r[k]["first_year_foreign"]
        out.append(row(name, g(r[k]["sensitivity_two_rows_by_team"]), g(r[k]["sensitivity_same_team_only"]), f"n {y['n']}、{f(y['mae'], d)} / {f(y['mae_const'], d)}、{y['cover_80']['k']} / {y['cover_80']['n']}"))
    out += ["", row("", "下限を満たした行", "採点", "予測が無い（うち来日 1 年目）", "2 行あって外した行", "予測があって下限に届かない（うち表に名前が無い）", "2025 年の値が無い"), row(*["---"] * 7)]
    for k, (name, d) in ROLE.items():
        c = r[k]["counts"]
        out.append(row(name, c["qualified_rows"], c["scored"], f"{c['qualified_not_forecast']}（{c['of_which_first_year_foreign']}）", c["qualified_dropped_two_rows"], f"{c['forecast_not_qualified']}（{c['forecast_name_not_on_page']}）", c["no_2025_value"]))
    out += ["", "### 取得元", ""] + [f"- {v['url']}（{v['fetched_utc']}、sha256 `{v['sha256']}`）" for v in r["pages"].values()]
    return "\n".join(out)


if __name__ == "__main__":
    print(tables(json.loads(Path(__file__).with_name("score_players_2026.json").read_text(encoding="utf-8"))))
