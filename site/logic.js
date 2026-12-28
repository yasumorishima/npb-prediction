/* What the page concludes from the data (no DOM; also run in Node by tests/test_site_front.py). */
"use strict";
const NPBLogic = (() => {
  const LGS = ["CL", "PL"];
  const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
  const within = (x, r) => x >= r[0] && x <= r[1];
  const most = (rows, key) => rows.reduce((a, b) => (b[key] > a[key] ? b : a));
  /* A finished season: who was seen as the champion / last, who was, the largest misses,
   * who fell outside the range and whose wins were the forecast to the win. */
  function verdict(res) {
    const lg = {};
    for (const l of LGS) {
      const t = res.teams.filter(r => r.lg === l), byRank = t.slice().sort((a, b) => a.rank - b.rank);
      lg[l] = { champ: byRank[0], fav: most(t, "p1"), last: byRank[byRank.length - 1], worst: most(t, "p6") };
    }
    const miss = res.teams.map(t => ({ team: t.team, d: t.W - t.med, t })).sort((a, b) => Math.abs(b.d) - Math.abs(a.d));
    return { lg, champHits: LGS.filter(l => lg[l].champ.team === lg[l].fav.team).length, lastHits: LGS.filter(l => lg[l].last.team === lg[l].worst.team).length,
      miss, outside: res.teams.filter(t => !within(t.W, t.r80)).map(t => t.team),
      exact: res.teams.filter(t => Math.round(t.med) === t.W).map(t => t.team),
      beats: ["pyth", "prev", "const"].filter(k => res.mae.model < res.mae[k]) };
  }
  // too few teams inside an 80% range: 0-6 of 12 (registered acceptance region 7-12)
  const tooNarrow = k80 => k80 < 7;

  // ---------- players ----------
  const LOW = new Set(["ERA", "WHIP", "FIP", "BB_pct", "BB9", "HR9", "mainp"]);
  const lowIsGood = (kind, col) => (col === "main" ? kind === "p" : LOW.has(col) || (kind === "h" && col === "SO"));
  /* Batters with 200 or more expected plate appearances; pitchers with 100 or more innings (starters) or 20-99 (relievers). */
  function group(kind, r) {
    if (kind === "h") return r.v.PA[0] >= 200 ? "h" : null;
    return r.v.IP[0] >= 100 ? "s" : r.v.IP[0] >= 20 ? "r" : null;
  }
  function sorted(rows, kind, col) {
    const s = lowIsGood(kind, col) ? 1 : -1;
    return rows.filter(r => r.v[col]).sort((a, b) => s * (a.v[col][0] - b.v[col][0]));
  }
  /* Place of a player among the regulars of the same group (equal values share a place), or null outside every group. */
  function place(all, kind, r, col) {
    const g = group(kind, r);
    if (!g || !r.v[col]) return null;
    const pool = all.filter(x => group(kind, x) === g && x.v[col]), s = lowIsGood(kind, col) ? 1 : -1;
    return { rank: 1 + pool.filter(x => s * (x.v[col][0] - r.v[col][0]) < 0).length, n: pool.length };
  }
  function fuzzy(s, variant) {
    const [from, to] = variant;
    return Array.from(String(s).replace(/[ \u3000]/g, "")).map(c => { const i = from.indexOf(c); return i < 0 ? c : to[i]; }).join("");
  }

  // ---------- past seasons ----------
  const seasonMiss = rows => (rows.every(r => r.pred != null) ? mean(rows.map(r => Math.abs(r.W - r.pred))) : null);
  /* Chances as whole times out of ten (largest remainders, so they add up to ten). */
  function outOfTen(p) {
    const t = p.reduce((a, b) => a + b, 0), v = p.map(q => 10 * q / t), n = v.map(Math.floor);
    let left = 10 - n.reduce((a, b) => a + b, 0);
    for (const i of v.map((q, i) => i).sort((a, b) => (v[b] - n[b]) - (v[a] - n[a]))) if (left-- > 0) n[i]++;
    return n;
  }
  return { outOfTen, LGS, mean, within, verdict, tooNarrow, lowIsGood, group, sorted, place, fuzzy, seasonMiss };
})();
if (typeof module !== "undefined") module.exports = NPBLogic;
