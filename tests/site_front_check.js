// Prints what site/logic.js concludes from data.json and from hand-made seasons; tests/test_site_front.py checks it.
const L = require("../site/logic.js"), D = JSON.parse(require("fs").readFileSync(process.argv[2], "utf8")), extra = JSON.parse(process.argv[3]);
const v = r => { const q = L.verdict(r); return { champHits: q.champHits, lastHits: q.lastHits, outside: q.outside, exact: q.exact, beats: q.beats, miss: q.miss.map(m => [m.team, m.d]) }; };
const out = { real: Object.fromEntries(Object.entries(D.results).map(([y, r]) => [y, v(r)])), made: extra.map(v), narrow: [6, 7].map(L.tooNarrow), order: {}, place: {}, season: Object.fromEntries(Object.entries(D.hist).map(([y, r]) => [y, L.seasonMiss(r)])) };
for (const [k, g, cols] of [["h", "h", ["main", "AVG", "HR", "wRC+"]], ["p", "s", ["main", "FIP", "SO", "K_pct", "BB_pct"]], ["p", "r", ["ERA", "WHIP"]]]) for (const c of cols) {
  const rows = L.sorted(D[k].filter(r => L.group(k, r) === g), k, c); out.order[`${g}.${c}`] = rows.map(r => [r.p, r.team, r.v[c][0]]); out.place[`${g}.${c}`] = rows.map(r => L.place(D[k], k, r, c));
}
out.none = D.h.filter(r => !L.group("h", r)).map(r => L.place(D.h, "h", r, "main"));
out.fuzzy = ["近藤　健介", "髙橋 宏斗"].map(s => L.fuzzy(s, D.variant));
console.log(JSON.stringify(out));
