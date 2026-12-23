// The home ballparks of the 12 teams (site/parks/) against the published figures, without a browser: node tests/site_park_check.js
"use strict";
const fs = require("fs"), path = require("path"), assert = require("assert"), root = path.join(__dirname, "..", "site"), P = require(path.join(root, "play.js")), Parks = require(path.join(root, "parks.js")), { HOMES } = require(path.join(root, "homes.js"));
const RAD = Math.PI / 180, FT = 0.3048, F = (p, a) => P.fence(p, a * RAD) * FT, H = (p, a) => P.wall(p, a * RAD) * FT;
const near = (a, b, d, m) => assert(Math.abs(a - b) <= d, `${m}: ${a.toFixed(2)}, expected ${b}`);
// metres: left pole, centre, right pole, height of the fence in centre field (figures of 2026)
const REAL = { koshien: [95, 118, 95, 2.6], jingu: [97.5, 120, 97.5, 3.3], yokohama: [94.2, 117.7, 94.2, 5], tokyo: [100, 122, 100, 4.24], nagoya: [100, 122, 100, 3.6], mazda: [101, 122, 100, 2.5], paypay: [100, 122, 100, 4.2], escon: [97, 122, 99, 2.8], zozo: [99.5, 122, 99.5, 3.3], rakuten: [100.1, 122, 100.1, 2], belluna: [100, 122, 100, 3.2], kyocera: [100, 122, 100, 4.2] };
assert.deepStrictEqual(Object.values(HOMES).sort(), Object.keys(REAL).sort()); assert.deepStrictEqual(fs.readdirSync(path.join(root, "parks")).sort(), Object.keys(REAL).map(k => `${k}.json`).sort());
const src = fs.readFileSync(path.join(root, "park.js"), "utf8"), kinds = new Set([...src.slice(src.indexOf("const KIND = {")).matchAll(/(?:^|[,{]\s)\s*([a-z]+): \(/gm)].map(m => m[1]));
for (const [k, [l, c, r, h]] of Object.entries(REAL)) {
  const raw = JSON.parse(fs.readFileSync(path.join(root, "parks", `${k}.json`), "utf8")), p = Parks.of(raw, 9999, false);
  near(F(p, -45), l, 0.6, `${k} left`); near(F(p, 0), c, 0.6, `${k} centre`); near(F(p, 45), r, 0.6, `${k} right`); near(H(p, 0), h, 0.1, `${k} height`);
  for (const [n] of raw.look.props || []) assert(kinds.has(n), `${k}: ${n}`);
  for (let a = -180; a < 180; a++) { const d = P.fence(p, a * RAD); assert(Number.isFinite(d) && d > 38 && d < 420, `${k} ${a}: ${d}`); let z = 0; for (const [d0, z0, d1, z1] of P.decks(p, a * RAD)) { assert(d1 > d0 && z1 > z0 && z0 >= z, `${k} deck ${a}`); z = z1; } }
}
console.log("parks: ok (12)");
