/* Wins as columns: the glass tube is the forecast, the gold collar its 80% range, the solid column the result.
 * items: [{name, color, med, r80 | null, act | null, from, to, href, top}] per row; from / to = place in the row before and after. */
import { open } from "./stand.js";
const UP = 0.1, STEP = 1.95; // one win = 0.1; distance between columns
export function towers(host, rows, o) {
  const n = Math.max(...rows.map(r => r.length)), done = rows.flat().some(q => q.act != null), slim = host.clientWidth < (rows.length > 1 ? 700 : 520), duo = slim && rows.length > 1, mid = !slim && rows.length > 1 && host.clientWidth < 900, T0 = 2.2, T1 = done ? 6.2 : T0, moves = rows.flat().some(q => q.from !== q.to), T2 = moves ? T1 + 2 : T1, dur = T2 + 0.3, tall = Math.max(...rows.flat().flatMap(q => [q.act || 0, q.med || 0, q.r80 ? q.r80[1] : 0])) * UP;
  const step = STEP, X = k => (k - (n - 1) / 2) * step;
  let sel = o.sel == null ? null : o.sel; const all = [], choose = z => { sel = z.q.id; P.B.at(P.t); P.redraw(); if (o.onPick) o.onPick(sel); };
  const P = open(host, {
    dur, text: o.text, parks: o.parks, fit: duo ? "duo" : mid ? "pair" : "", say: t => (t < T0 ? o.say[0] : done && t < T1 ? o.say[1] : moves && t < dur - 0.02 ? o.say[2] : ""), names: o.names, across: rows.length, aspect: duo ? 1.35 : slim ? (n > 7 ? 1.05 : 1.12) : mid ? 2.2 : Math.max(rows.length > 1 ? 2.45 : 2.1, host.clientWidth / 480),
    cam: { look: [0, tall * 0.5 - (slim ? 0.45 : 0.1) + (o.parks ? 0.55 : 0), 0], a: -0.16, up: 0.14, wide: n * step + 0.9, tall: tall + 3.4 + (o.parks ? (slim ? 1.7 : 1) : 0), sway: 0.14 },
    build(T, { ease, clamp, lam, flat }) {
      const tags = [], out = rows.map((row, ri) => {
        const g = new T.Group(), base = new T.Mesh(new T.BoxGeometry(n * step + 0.5, 0.16, 2.6), lam("#a9683f")); base.position.y = 0.05; g.add(base);
        for (const q of row) {
          const c = new T.Group(), R = 0.6, H = 0.13; g.add(c); const mark = new T.Mesh(new T.TorusGeometry(0.98, 0.09, 8, 44), flat("#ffffff")); mark.rotation.x = Math.PI / 2; mark.position.y = H; c.add(mark);
          const disc = new T.Mesh(new T.CylinderGeometry(0.88, 0.88, 0.06, 36), lam("#e8e4da")); disc.position.y = H; c.add(disc);
          const solid = new T.Group(); c.add(solid); const col = new T.Mesh(new T.CylinderGeometry(R, R, 1, 36), lam(q.color)); solid.add(col); const seams = []; for (let w = 10; w < 100; w += 10) { const m = new T.Mesh(new T.TorusGeometry(R + 0.005, 0.022, 6, 40), flat("#ffffff", { transparent: true, opacity: 0.5 })); m.rotation.x = Math.PI / 2; m.position.y = H + w * UP; c.add(m); seams.push([m, w]); }
          const glass = new T.Mesh(new T.CylinderGeometry(0.74, 0.74, 1, 36, 1, true), flat("#dfe9ff", { transparent: true, opacity: 0.17, side: T.DoubleSide, depthWrite: false })), rim = new T.Mesh(new T.TorusGeometry(0.74, 0.05, 8, 44), flat("#ffffff")); rim.rotation.x = Math.PI / 2; if (q.med != null) c.add(glass, rim);
          let band = null; if (q.r80) { const h = (q.r80[1] - q.r80[0]) * UP; band = new T.Mesh(new T.CylinderGeometry(0.84, 0.84, h, 40, 1, true), flat("#ffc857", { transparent: true, opacity: 0, side: T.DoubleSide, depthWrite: false })); band.position.y = H + (q.r80[0] + q.r80[1]) / 2 * UP; c.add(band); }
          const z = { q, c, now: 0, x: 0, h: 0 }; all.push(z); c.userData.z = z;
          z.at = t => {
            mark.visible = q.id != null && q.id === sel;
            const a = ease(t / (T0 * 0.8)), b = q.act == null ? 0 : clamp((t - T0) / (T1 - T0 - 0.3), 0, 1), m = T2 > T1 ? ease((t - T1) / (T2 - T1)) : 1, fh = Math.max(0.02, (q.med || 0) * UP * a); glass.scale.y = fh; glass.position.y = H + fh / 2; rim.position.y = H + fh; if (band) band.material.opacity = 0.42 * clamp((t - T0 * 0.6) / 0.5, 0, 1);
            z.now = (q.act || 0) * (1 - (1 - b) ** 1.6); const sh = Math.max(0.001, z.now * UP); col.scale.y = sh; col.position.y = H + sh / 2; solid.visible = z.now > 0.2; seams.forEach(([s, w]) => { s.visible = z.now > w; });
            z.m = m; z.x = X(q.from + (q.to - q.from) * m); c.position.set(z.x, 0, q.from === q.to ? 0 : Math.sin(Math.PI * m) * (q.to < q.from ? 1.5 : -1.5)); z.h = H + Math.max(sh, fh, band && t > T0 * 0.6 ? q.r80[1] * UP : 0); z.t = t;
          };
          tags.push({ row: ri, below: true, get low() { const lv = duo ? 3 : 2; return (slim || rows.length > 1) && n < 8 ? (duo ? 14 : mid ? 17 : 21) * ((q.from % lv) * (1 - z.m) + (q.to % lv) * z.m) : 0; }, href: q.href, tap: o.onPick && (() => choose(z)), on: () => q.id != null && q.id === sel, cls: "nm", html: q.name, at: () => [z.x, 0.02, c.position.z + 1.25] });
          tags.push({ row: ri, cls: `vl${q.cls ? ` ${q.cls}` : ""}`, html: "<b></b>", at: t => (t < T0 * 0.5 || (t > T1 && t < T2 && q.from !== q.to) ? null : [z.x, z.h + 0.12, c.position.z]), text: t => (q.act == null || t < T0 ? o.num(q.med) : o.num(z.now)) + (t >= dur - 0.05 && q.top ? `${duo || mid ? "" : " "}${q.top}` : "") });
        } return g;
      });
      return { rows: out, tags, all, at: t => all.forEach(z => z.at(t)), pick: o.onPick && ((ray, i) => { let m = (ray.intersectObject(out[i], true)[0] || {}).object; while (m && !m.userData.z) m = m.parent; if (m) choose(m.userData.z); }) };
    },
  });
  P.choose = id => { const z = all.find(a => a.q.id === id); if (z) choose(z); }; P.picked = () => sel; return P;
}
