/* NPB forecasts and results — static site (GitHub Pages).
 * Data: data.json, written by site_build/build.py from the published forecasts and the registered scoring.
 * Address: #result[/<year>], #team/<team>, #players/<bat|pit|rel|new>?team=&q=&sort=&p=, #past/<year>, #how. */
"use strict";
const L = NPBLogic;
let D = null, LANG = "ja", SHOWN = 30;
try { if (localStorage.getItem("npb_lang") === "en") LANG = "en"; } catch (e) { /* storage blocked */ }
const X = () => TXT[LANG], $ = s => document.querySelector(s);
const esc = s => String(s == null ? "" : s).replace(/[&<>"']/g, c => `&#${c.charCodeAt(0)};`);
const pct = p => (p > 0 && p < 0.01 ? (LANG === "ja" ? "1%未満" : "under 1%") : `${Math.round(100 * p)}%`);
const f0 = n => String(Math.round(n)), f1 = n => n.toFixed(1), sg = (n, d = 1) => (n > 0 ? "+" : n < 0 ? "−" : "±") + Math.abs(n).toFixed(d);
const tn = t => (LANG === "en" ? D.teams.en[t] || t : t);
const link = (h, t, c) => `<a href="${esc(h)}"${c ? ` class="${c}"` : ""}>${esc(t)}</a>`;
const tlink = t => link(`#team/${encodeURIComponent(t)}`, tn(t));
const resYear = () => (D.results[D.year] ? D.year : null);

// ---------- charts (HTML) ----------
/* One line per row: range, forecast, result on a common axis. rows: {html, r80, r95, med, act, note, cls} */
function ranges(rows, dom, label) {
  const [a, b] = dom, x = v => `${(100 * (v - a) / (b - a)).toFixed(2)}%`, w = r => `left:${x(r[0])};width:${(100 * (r[1] - r[0]) / (b - a)).toFixed(2)}%`;
  const ticks = []; for (let t = Math.ceil(a / 10) * 10; t < b; t += 10) ticks.push(t);
  const grid = ticks.map(t => `<i class="g" style="left:${x(t)}"></i>`).join("");
  return `<div class="rg" role="list">${rows.map(r => `<div class="rg-r ${r.cls || ""}" role="listitem"><div class="rg-l">${r.html}</div>
    <div class="rg-t" aria-hidden="true">${grid}${r.r95 ? `<i class="b95" style="${w(r.r95)}"></i><i class="b80" style="${w(r.r80)}"></i>` : ""}${r.med != null && r.act != null ? `<i class="ln" style="${w([Math.min(r.med, r.act), Math.max(r.med, r.act)])}"></i>` : ""}${r.med != null ? `<i class="med" style="left:${x(r.med)}"></i>` : ""}${r.act != null ? `<i class="act" style="left:${x(r.act)}"></i>` : ""}</div>
    <div class="rg-v">${r.note}</div></div>`).join("")}<div class="rg-r ax" aria-hidden="true"><div></div><div class="rg-t">${ticks.map(t => `<span style="left:${x(t)}">${t}</span>`).join("")}</div><div class="rg-v">${esc(label || "")}</div></div></div>`;
}
const domain = v => [Math.floor((Math.min(...v) - 2) / 5) * 5, Math.ceil((Math.max(...v) + 2) / 5) * 5];
const key = (act, med, band) => `<p class="key small">${act ? `<span><i class="k act"></i>${esc(X().key_act)}</span>` : ""}<span><i class="k med"></i>${esc(med)}</span>${band ? `<span><i class="k b80"></i>${esc(X().key_80)}</span><span><i class="k b95"></i>${esc(X().key_95)}</span>` : ""}</p>`;
function bars(rows, fmt) {
  const m = Math.max(...rows.map(r => r.v));
  return `<div class="bars">${rows.map(r => `<div class="${r.on ? "on" : ""}"><span>${r.html}</span><i><b style="width:${(100 * r.v / m).toFixed(1)}%"></b></i><strong>${esc(fmt(r.v))}</strong></div>`).join("")}</div>`;
}
/* The regulars of a group as dots; the player on top. Good is always to the right. */
function strip(pool, r, kind) {
  const v = pool.map(p => p.v.main[0]), low = kind === "p", me = r.main, ci = r.ci ? [r.ci[1], r.ci[2]] : [me, me];
  let a = Math.min(...v, me, ci[0]), b = Math.max(...v, me, ci[1]); const pad = (b - a) * 0.03; a -= pad; b += pad;
  const x = n => (100 * (low ? b - n : n - a) / (b - a)), f = n => (low ? n.toFixed(2) : num3(n));
  const ends = low ? [b - pad, a + pad] : [a + pad, b - pad];
  return `<div class="strip" aria-hidden="true">${r.ci ? `<i class="b80" style="left:${Math.min(x(ci[0]), x(ci[1])).toFixed(2)}%;width:${Math.abs(x(ci[1]) - x(ci[0])).toFixed(2)}%"></i>` : ""}${v.map(n => `<i class="d" style="left:${x(n).toFixed(2)}%"></i>`).join("")}<i class="act" style="left:${x(me).toFixed(2)}%"></i></div>
    <div class="ends small muted"><span>${f(ends[0])}</span><span>${f(ends[1])}</span></div>`;
}

// ---------- why this forecast? (research/team_<year>/why.py) ----------
/* Place of a team among the 12: more runs scored, or fewer runs allowed, is better. */
const placeIn = (when, key, t) => { const v = q => D.why.teams[q][when][key], s = key === "rs" ? 1 : -1; return 1 + Object.keys(D.why.teams).filter(q => s * v(q) > s * v(t) + 1e-9).length; };
/* Bars to the left and right of an average team, in wins: the forecast above, the season below. */
function whyBars(t) {
  const z = X().why, w = D.why.teams[t], m = Math.max(6, ...["bat", "pit", "rest"].flatMap(k => [w.frozen[k] || 0, w.real[k]].map(Math.abs)));
  const bar = (c, v) => { const d = Math.min(50, 50 * Math.abs(v) / m), r = Math.round(v); return `<div class="wb ${c}"><span>${esc(z[c])}</span><i><b class="${v < 0 ? "neg" : ""}" style="${v < 0 ? "right" : "left"}:50%;width:${d.toFixed(1)}%"></b></i><strong>${esc(r ? z.w(r) : z.w0)}</strong></div>`; };
  return `<div class="card why"><p class="small ink2">${esc(z.axis)}</p>${["bat", "pit", "rest"].map(k => `<div class="wg"><h3>${esc(z.part[k])}<small>${esc(z.part_n[k])}</small></h3>${k === "rest" ? "" : bar("fore", w.frozen[k])}${bar("act", w.real[k])}</div>`).join("")}
    <p class="wsum"><span><i class="k med"></i>${esc(z.fore)} <b>${esc(X().wins(f0(w.frozen.med)))}</b></span><span><i class="k act"></i>${esc(z.act)} <b>${esc(X().wins(w.real.W))}</b></span></p></div>`;
}
/* Twelve places in a row, the team's own one filled: last season, the forecast, this season. */
const places = (t, key) => `<div class="card pls"><h3>${esc(X().why.pl[key])}</h3>${["last", "frozen", "real"].map(k => { const n = placeIn(k, key, t); return `<div class="${k}"><span>${esc(X().why.when[k](D.year))}</span><i aria-hidden="true">${Array.from({ length: 12 }, (_, i) => `<b class="${i + 1 === n ? "on" : ""}">${i + 1 === n ? n : ""}</b>`).join("")}</i><strong>${esc(X().why.nth(n))}${w0(t, k, key)}</strong></div>`; }).join("")}${note(t, key)}</div>`;
/* A place far from last season's needs a reason. */
function note(t, key) {
  const z = X().why, a = placeIn("last", key, t), b = placeIn("frozen", key, t), w = D.why.teams[t]; if (Math.abs(a - b) < 4) return "";
  if (key === "rs") return `<p class="small ink2">${esc(z.far_rs(a, b))}</p>`; return b > a && w.extra.IP >= 160 ? `<p class="small ink2">${esc(z.far_ra(a, b, w.extra.p.length))}</p>` : `<p class="small ink2">${esc(z.far(a, b))}</p>`;
}
const w0 = (t, k, key) => (k === "frozen" ? "" : `<small>${esc(X().why.runs(D.why.teams[t][k][key.toUpperCase()]))}</small>`);
function whyTeam(t) {
  if (!D.why) return "";
  const z = X().why, w = D.why.teams[t], d = { bat: w.real.bat - w.frozen.bat, pit: w.real.pit - w.frozen.pit, rest: w.real.rest }, big = Object.keys(d).sort((a, b) => Math.abs(d[b]) - Math.abs(d[a]))[0], n = Math.round(Math.abs(d[big]));
  const lv = v => (Math.abs(v) < 1.5 ? 1 : v > 0 ? 2 : 0), sums = [D.why.avg_real, w.real.bat, w.real.pit, w.real.rest, w.real.W].map(Math.round);
  const by = w.who.slice().sort((a, b) => b.gain - a.gain), who = [...by.filter(q => q.gain > 0.5).slice(0, 4), ...by.filter(q => q.gain < -0.5).slice(-4)], m = Math.max(...who.map(q => Math.abs(q.gain)));
  const page = q => { const p = D[q.k].find(r => r.p.replace(/\u3000/g, " ") === q.p && r.team === t); return p ? link(pHref(q.k, p), q.p) : esc(q.p); };
  const names = w.back.map(q => q.p), off = w.fixed.med - w.frozen.med, ex = w.extra;
  return `<section id="why"><h2>${esc(z.h)}</h2><p class="big">${esc(z.lead(lv(w.frozen.bat), lv(w.frozen.pit), f0(w.frozen.med)))}</p>${whyBars(t)}<div class="card"><h3>${esc(z.diff_h)}</h3><p>${esc(z.big[big](n, d[big] > 0, w.real.RS, w.real.RA, Math.round(D.why.avg_real + w.real.bat + w.real.pit), w.real.W))}</p><p class="eq">${esc(z.sum(sums))}${sums.slice(0, 4).reduce((a, b) => a + b, 0) === sums[4] ? "" : `<small> ${esc(z.round)}</small>`}</p></div><div class="two">${places(t, "rs")}${places(t, "ra")}</div>
    <div class="card"><h3>${esc(z.who_h)}</h3><p class="small ink2">${esc(z.who_n)}</p><div class="who">${who.map(q => `<div class="wb fore"><span>${page(q)}<small class="muted"> ${esc(q.k === "h" ? z.bat(num3(q.v)) : z.pit(q.v.toFixed(2)))}</small></span><i><b class="${q.gain < 0 ? "neg" : ""}" style="${q.gain < 0 ? "right" : "left"}:50%;width:${(50 * Math.abs(q.gain) / m).toFixed(1)}%"></b></i><strong>${esc(z.gain(Math.round(q.gain)))}</strong></div>`).join("")}</div></div>
    <div class="card"><h3>${esc(z.fix_h)}</h3><ul class="fx">${names.length ? `<li>${esc(z.fix_out(names))}</li>` : ""}${ex.PA ? `<li>${esc(z.fix_pa(ex.h, ex.PA))}</li>` : ""}${ex.IP ? `<li>${esc(z.fix_ip(ex.p, ex.IP))}</li>` : ""}${names.length || ex.PA || ex.IP ? "" : `<li>${esc(z.fix_none)}</li>`}</ul><p class="big">${esc(z.fix_sum(f0(w.frozen.med), f0(w.fixed.med)))}</p><p class="small ink2">${esc(z.fix_n)} ${link("#result?fix=1", z.fix_go)}</p></div></section>`;
}
/* The two mistakes, and the forecast with both corrected. Found after the season: shown, not scored. */
function fixSection(res) {
  const z = X().why, W = D.why, T = W.teams, dom = domain(Object.values(T).flatMap(q => [q.frozen.med, q.fixed.med, q.real.W])), at = v => `${(100 * (v - dom[0]) / (dom[1] - dom[0])).toFixed(2)}%`;
  const ticks = []; for (let v = Math.ceil(dom[0] / 10) * 10; v <= dom[1]; v += 10) ticks.push(v); const grid = ticks.map(v => `<i class="g" style="left:${at(v)}"></i>`).join(""), axis = `<div class="rg-r ax" aria-hidden="true"><div></div><div class="rg-t">${ticks.map(v => `<span style="left:${at(v)}">${v}</span>`).join("")}</div><div></div></div>`;
  const row = (t, i) => { const q = T[t.team], a = q.frozen.med, b = q.fixed.med; return `<div class="rg-r"><div class="rg-l"><b class="rk">${i + 1}</b>${tlink(t.team)}</div><div class="rg-t" aria-hidden="true">${grid}<i class="ln" style="left:${at(Math.min(a, b))};width:${(100 * Math.abs(a - b) / (dom[1] - dom[0])).toFixed(2)}%"></i><i class="old" style="left:${at(a)}"></i><i class="med" style="left:${at(b)}"></i><i class="act" style="left:${at(q.real.W)}"></i></div><div class="rg-v">${esc(f0(a))} → <b>${esc(f0(b))}</b><small>${esc(z.real(q.real.W, t.rank))}</small></div></div>`; };
  const fav = l => res.teams.filter(t => t.lg === l).sort((a, b) => T[b.team].fixed.p1 - T[a.team].fixed.p1), balls = l => { const f = fav(l), ns = L.outOfTen(f.map(t => T[t.team].fixed.p1)); return `<div class="card"><h3>${esc(z.ten_h(X().lg[l]))}</h3><div class="ten">${f.map((t, i) => { const n = ns[i]; return n ? `<div><span>${esc(tn(t.team))}</span><i aria-hidden="true">${`<b style="background:${TEAM_C[t.team]}"></b>`.repeat(n)}</i><strong>${esc(z.times(n))}</strong></div>` : ""; }).join("")}</div></div>`; };
  const rail = (rows) => `<div class="bars">${rows.map(([t, v, c, s]) => `<div class="${c}"><span>${esc(t)}</span><i><b style="width:${v}%"></b></i><strong>${esc(s)}</strong></div>`).join("")}</div>`;
  const over = Object.values(T).filter(q => q.extra.PA >= 300).length;
  return `<section id="fix"><h2>${esc(z.f_h)}</h2><p>${esc(z.f_lead)}</p>
    <div class="three"><div class="card"><h3>${esc(z.m1_h(W.back_n))}</h3><div class="dots" aria-hidden="true">${"<b></b>".repeat(W.back_n)}</div><p>${esc(z.m1_t)}</p></div>
      <div class="card"><h3>${esc(z.m2_h)}</h3>${rail([[z.m2_a, 88, "", String(W.pa)], [z.m2_b, 88 * (W.pa + 300) / W.pa, "on", String(W.pa + 300)]])}<p>${esc(z.m2_t(over))}</p></div>
      <div class="card"><h3>${esc(z.m3_h)}</h3>${rail([[z.m3_a, 45 * W.per_ops, "on", z.m3_v(Math.round(10 * W.per_ops))], [z.m3_b, 45, "", z.m3_v(10)]])}<p>${esc(z.m3_t)}</p></div></div>
    <h3 class="gap">${esc(z.c_h)}</h3><p class="small ink2">${esc(z.c_n)}</p><p class="key small"><span><i class="k old"></i>${esc(z.k_old)}</span><span><i class="k med"></i>${esc(z.k_new)}</span><span><i class="k act"></i>${esc(X().key_act)}</span></p>
    <div class="two">${L.LGS.map(l => `<div class="card"><h3>${esc(X().lg[l])}</h3><div class="rg">${axis}${res.teams.filter(t => t.lg === l).sort((a, b) => T[b.team].fixed.med - T[a.team].fixed.med || T[b.team].fixed.p1 - T[a.team].fixed.p1).map(row).join("")}</div></div>`).join("")}</div>
    <div class="two gap">${L.LGS.map(balls).join("")}</div><p class="small ink2">${esc(z.ten_n)}</p><p class="alert">${esc(z.sorry)} ${link("#team/中日", z.sorry_go)}</p><p class="small ink2">${esc(z.f_note)}</p>
    <h3 class="gap">${esc(z.n_h)}</h3><p>${esc(z.n_lead(W.past.n))}</p>
    <div class="two nxt"><div class="card"><h3>${esc(z.n1_h)}</h3><div class="ten">${[0, 1].map(i => `<div><span>${esc(z.n_k[i])}</span><i aria-hidden="true">${Array.from({ length: 10 }, (_, k) => `<b style="background:linear-gradient(90deg, var(--fore) ${Math.round(100 * Math.min(1, Math.max(0, 10 * W.past.in80[i] / W.past.n_w - k)))}%, transparent 0)"></b>`).join("")}</i><strong>${esc(z.n1_v(W.past.in80[i], W.past.n_w))}</strong></div>`).join("")}</div><p>${esc(z.n1_t(W.past.half.map(f0)))}</p></div>
      <div class="card"><h3>${esc(z.n2_h)}</h3>${rail([0, 1].map(i => [z.n_k[i], 11 * W.past.mae[i], i ? "on" : "", X().wins(W.past.mae[i].toFixed(1))]))}<p>${esc(W.past.reading === "better" ? z.n2_yes : z.n2_t)}</p></div></div></section>`;
}

// ---------- the columns in 3D ----------
const TEAM_C = { "阪神": "#f0c419", "DeNA": "#2f8fe0", "巨人": "#f07a1a", "中日": "#3d66d8", "広島": "#dc3038", "ヤクルト": "#35a866", "ソフトバンク": "#e8cf4a", "日本ハム": "#4b93cf", "オリックス": "#6677c9", "楽天": "#b13a4e", "西武": "#4470c4", "ロッテ": "#a3abba" };
/* rows of columns; without WebGL the charts below say the same: the fold that holds them is opened. */
async function stage(host, rows, say, tube, pick, homes) { // two rows = the two leagues; each stands in the ballpark of its first club, or of the club that is chosen
  const x = X(), alive = host.closest("article"), key = `<p class="key small only3"><span><i class="k col"></i>${esc(x.k3[0])}</span><span><i class="k tube"></i>${esc(tube || x.k3[1])}</span>${rows.flat().some(q => q.r80) ? `<span><i class="k ring"></i>${esc(x.key_80p)}</span>` : ""}${rows.flat().some(q => q.cls === "miss") ? `<span class="hot">${esc(x.key_out)}</span>` : ""}</p>`;
  host.insertAdjacentHTML("afterend", rows.flat().some(q => q.act != null) ? key : key.replace(/<span>.*?<\/span>/, ""));
  const short = host.clientWidth < (rows.length < 2 ? (LANG === "en" ? 520 : 0) : LANG === "en" ? 900 : 700); // the bare number where "79 wins" would touch the next column
  try { const [m, parks] = await Promise.all([import("./towers.js"), homesOf(homes || rows.map(r => r.find(q => q.to === 0).id))]); if (!alive.isConnected) return;
    const on = pick && (id => { pick.on(id); homesOf([id]).then(([f]) => { if (f && P.picked() === id) P.park(rows.findIndex(r => r.some(q => q.id === id)), f); }); }), P = m.towers(host, rows, { parks, text: pick ? { ...x.ui3, play: x.play_s } : x.ui3, say, sel: pick && pick.sel, onPick: on, names: rows.length > 1 ? L.LGS.map(l => esc(x.lg[l])) : [], num: n => (short ? f0(n) : x.wins(f0(n))) }); } catch (e) { host.innerHTML = `<p class="alert">${esc(x.no3d)}</p>`; const page = alive; if (page) { page.classList.add("no3"); page.querySelectorAll("details.deep").forEach(d => { d.open = true; }); } }
}
/* a league: first in the order of the forecast, at the end in the order of the season */
function league3(teams, res) {
  const f = teams.slice().sort((a, b) => b.med - a.med), to = res ? teams.slice().sort((a, b) => a.rank - b.rank) : f;
  return f.map((t, i) => ({ id: t.team, name: esc(tn(t.team)), color: TEAM_C[t.team], med: t.med, r80: t.r80 || null, act: res ? t.W : null, from: i, to: to.indexOf(t), href: `#team/${encodeURIComponent(t.team)}`, top: res && t.rank === 1 ? "🏆" : "", cls: res && t.r80 && !L.within(t.W, t.r80) ? "miss" : "" }));
}

// ---------- the season ----------
/* First page: a league as lines, in the order of the season. Ring = forecast, dot = wins, orange = outside the 80% range; the marks stand at the rounded numbers that are written. */
function lines(res, v) {
  const x = X(), dom = domain(res.teams.flatMap(t => [Math.round(t.med), t.W])), at = n => 100 * (n - dom[0]) / (dom[1] - dom[0]), p = n => `${n.toFixed(2)}%`;
  const row = t => { const m = Math.round(t.med), a = at(m), b = at(t.W), out = v.outside.includes(t.team);
    return `<li><a href="#team/${encodeURIComponent(t.team)}"${out ? ' class="off"' : ""}><b class="rk">${t.rank}</b><span class="tm">${esc(tn(t.team))}</span><span class="dt" aria-hidden="true"><i class="ln" style="left:${p(Math.min(a, b))};width:${p(Math.abs(a - b))}"></i><i class="med" style="left:${p(a)}"></i><i class="act" style="left:${p(b)}"></i></span><span class="vv">${m} → <b>${esc(x.l_w(t.W))}</b>${out ? `<span class="vh">${esc(t.W > t.r80[1] ? x.out_hi : x.out_lo)}</span>` : ""}</span><svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M9 6l6 6-6 6"/></svg></a></li>`; };
  return L.LGS.map(l => { const c = v.lg[l], ok = c.champ.team === c.fav.team; return `<section class="card lgt"><div><h2>${esc(x.lg[l])}</h2><span class="${ok ? "good" : "ink2"}">${esc(ok ? x.l_hit : x.l_miss(tn(c.fav.team)))}</span></div><ol>${res.teams.filter(t => t.lg === l).sort((a, b) => a.rank - b.rank).map(row).join("")}</ol></section>`; }).join("");
}
function teamRows(teams, res) {
  return teams.map(t => {
    const out = res && !L.within(t.W, t.r80), hi = res && t.W > t.r80[1];
    return { html: `${res ? `<b class="rk">${t.rank}</b>` : ""}${tlink(t.team)}`, r80: t.r80, r95: t.r95, med: t.med, act: res ? t.W : null, cls: out ? "out" : "",
      note: res ? `<b>${esc(X().wins(t.W))}</b> <span class="${out ? "hot" : "muted"}">${esc(sg(t.W - t.med))}${out ? `<small>${esc(hi ? X().out_hi : X().out_lo)}</small>` : ""}</span>` : `<b>${esc(X().wins(f0(t.med)))}</b> <span class="muted">${f0(t.r80[0])}–${f0(t.r80[1])}</span>` };
  });
}
function leagues(teams, res) {
  const dom = domain(teams.flatMap(t => [...t.r95, res ? t.W : t.med]));
  return `<div class="two">${L.LGS.map(l => `<div class="card"><h3>${esc(X().lg[l])}</h3>${ranges(teamRows(teams.filter(t => t.lg === l), res), dom)}</div>`).join("")}</div>`;
}
function pageResult(h, arg) {
  const x = X(), y = Object.hasOwn(D.results, arg) ? +arg : D.year, res = D.results[y];
  if (!res) {
    const prev = Object.keys(D.results).sort().pop();
    h.innerHTML = `<h1>${esc(x.f_h(y))}</h1><p class="lead">${esc(x.f_lead)}</p><div class="stage3"></div>${prev ? `<p>${link(`#result/${prev}`, x.f_prev(prev))}</p>` : ""}
      <section><h2>${esc(x.chart_f)}</h2>${key(false, x.key_med, true)}${leagues(D.forecast, false)}<p class="muted small">${esc(x.chart_nf)}</p></section>`;
    stage(h.querySelector(".stage3"), L.LGS.map(l => league3(D.forecast.filter(t => t.lg === l), false)), x.say3);
    return;
  }
  const v = L.verdict(res), m = res.mae, two = f1(m.model), champ = L.LGS.map(l => { const c = v.lg[l]; return c.champ.team === c.fav.team ? x.c1_t(tn(c.champ.team), pct(c.champ.p1)) : x.c1_miss(tn(c.champ.team), pct(c.champ.p1), tn(c.fav.team)); });
  const why = v.beats.length === 3 ? x.c2_none : !v.beats.includes("pyth") ? x.c2_pyth(f1(m.pyth)) : x.c2_other, names = k => L.LGS.map(l => tn(v.lg[l][k].team));
  const found = y === 2026, shown = y === D.year && D.why; // the two mistakes of the 2026 forecast; the pictures of them belong to the season shown
  h.innerHTML = `<div class="res">
    <div class="r-head"><h1><span>${esc(x.r_h(y))}</span>${LANG === "en" ? " " : ""}<span>${esc(x.r_win[v.champHits])}</span></h1><p class="lead">${esc(x.r_last(names("worst"), names("last"), v.lastHits))}</p>${found ? `<p id="note">${esc(x.fix_1)}</p>` : ""}</div>
    <figure class="r-pic"><div class="stage3"></div><figcaption class="only3">${esc(x.pic)}</figcaption><p class="tell" id="tell" aria-live="polite"></p></figure>
    <div class="r-stat"><dl class="nums"><div><dt>${esc(x.n_off)}</dt><dd>${esc(x.about(Math.round(m.model)))}</dd></div><div><dt>${esc(x.n_same)}</dt><dd>${esc(x.teams(v.exact.length))}</dd></div></dl><p>${esc(x.s2_t)}${LANG === "en" ? " " : ""}${esc(v.beats.length === 3 ? x.s2_ok : v.beats.includes("pyth") ? x.c2_other : x.s2_no)}</p></div>
    <div class="r-list"><div class="two">${lines(res, v)}</div><p class="key"><span><i class="k med"></i>${esc(x.l_med)}</span><span><i class="k act"></i>${esc(x.l_act)}</span><span>${esc(x.l_num)}</span><span>${esc(x.l_out)}</span></p></div>
    ${found ? `<div class="r-more"><div class="alert" id="left"><p><b>${esc(x.fix_b)}</b>${LANG === "en" ? " " : ""}${esc(x.fix_t(names("fav")))}</p>${shown ? link("#result?fix=1", x.fix_go) : link(`${GH}/blob/main/data/backtest/2026_team_result.md`, x.fix_go)}</div></div>` : ""}</div>
    <section><h2>${esc(x.miss_h)}</h2><div class="three">${v.miss.slice(0, 3).map(s => `<a class="card go" href="#team/${encodeURIComponent(s.team)}"><b>${esc(tn(s.team))}</b><span class="big">${esc(x.more_less(Math.abs(s.t.W - Math.round(s.t.med)), s.d > 0))}</span><span class="ink2">${esc(x.miss_t(Math.round(s.t.med), s.t.W))}</span></a>`).join("")}</div></section>
    ${shown ? fixSection(res) : ""}
    <details class="deep"><summary>${esc(x.deep)}</summary>
    <div class="three">
      <div class="card ans"><h2>${esc(x.c1_h)}</h2><p class="big">${esc(x.c1[v.champHits])}</p><ul>${champ.map(c => `<li>${esc(c)}</li>`).join("")}</ul>${Math.max(...L.LGS.map(l => v.lg[l].fav.p1)) < 0.5 ? `<p class="ink2 small">${esc(x.c1_low)}</p>` : ""}</div>
      <div class="card ans"><h2>${esc(x.c2_h)}</h2><p class="big">${esc(x.c2(two))}</p><p>${esc(why)}</p></div>
      <div class="card ans"><h2>${esc(x.c3_h)}</h2><p class="big">${esc(x.c3(res.k80))}</p><p>${esc(L.tooNarrow(res.k80) ? x.c3_narrow : x.c3_ok)}</p></div>
    </div>
    <section><h2>${esc(x.chart_h)}</h2>${key(true, x.key_med, true)}${leagues(res.teams, true)}<p class="muted small">${esc(x.chart_n)}</p></section>
    <div class="two"><section><h2>${esc(x.cmp_h)}</h2><div class="card">${bars(["model", "pyth", "prev", "const"].map(k => ({ html: esc(x.cmp[k]), v: m[k], on: k === "model" })), n => n.toFixed(2))}<p class="muted small">${esc(x.cmp_n)}</p></div></section>
    <section><h2>${esc(x.last_h)}</h2><div class="card"><p><b>${esc(x.last[v.lastHits])}</b></p>${L.LGS.map(l => { const c = v.lg[l]; return `<p>${esc(x.last_t(x.lg[l], tn(c.worst.team), pct(c.worst.p6), tn(c.last.team), pct(c.last.p6)))}</p>`; }).join("")}</div></section></div>
    ${y === 2026 ? `<section><h2>${esc(x.pl_h)}</h2><p>${esc(x.pl_t)}</p><p>${link("#players", x.pl_go)}　${link(`${GH}/blob/main/data/backtest/2026_player_final_result.md`, x.pl_l)}</p></section>` : ""}
    <p class="ink2 small rule">${esc(x.reg)} ${link(`${GH}/blob/main/data/backtest/${y}_team_result.md`, x.reg_l)}</p></details>`;
  const tell = id => { const t = res.teams.find(q => q.team === id), d = t.W - Math.round(t.med); h.querySelector("#tell").innerHTML = `<b>${esc(tn(id))}</b> ${esc(x.tell(Math.round(t.med), t.W, Math.abs(d), d > 0, t.rank))} ${link(`#team/${encodeURIComponent(id)}`, x.tell_go)}`; };
  stage(h.querySelector(".stage3"), L.LGS.map(l => league3(res.teams.filter(t => t.lg === l), true)), x.say3, "", { sel: v.lg.CL.champ.team, on: tell });
}

// ---------- a team ----------
function pageTeam(h, arg) {
  const x = X(), t = D.teams.order.includes(arg) ? arg : null;
  const chips = L.LGS.map(l => `<div class="chips"><span class="muted small">${esc(x.lg[l])}</span>${D.teams.order.filter(q => D.teams.central.includes(q) === (l === "CL")).map(q => link(`#team/${encodeURIComponent(q)}`, tn(q), q === t ? "b on" : "b")).join("")}</div>`).join("");
  if (!t) { h.innerHTML = `<h1>${esc(x.t_h)}</h1><p class="lead">${esc(x.t_pick)}</p>${chips}`; return; }
  const f = D.forecast.find(r => r.team === t), res = D.results[D.year], r = res && res.teams.find(q => q.team === t), r80 = f.r80.map(f0);
  const n = res && res.teams.filter(q => q.lg === f.lg).length, happened = r && [r.rank === 1, r.rank <= 3, r.rank === n];
  const past = Object.keys(D.hist).map(y => ({ y: +y, q: D.hist[y].find(s => s.team === t) })).filter(p => p.q);
  for (const y of Object.keys(D.results)) { const q = D.results[y].teams.find(s => s.team === t); past.push({ y: +y, q: { W: q.W, L: q.L, rank: q.rank, pred: q.med }, real: q }); }
  past.sort((a, b) => b.y - a.y);
  const line = past.filter(p => p.q.pred != null), dom = domain(line.flatMap(p => [p.q.W, p.q.pred, ...(p.real ? p.real.r95 : [])]));
  const mini = (kind, cols, use) => { const rows = L.sorted(D[kind].filter(p => p.team === t), kind, use).slice(0, 8);
    return `<div class="wide"><table class="t"><thead><tr><th>${esc(x.th.name)}</th>${cols.map(c => `<th>${esc(colName(kind, c))}</th>`).join("")}</tr></thead><tbody>${rows.map(p => `<tr><td>${link(pHref(kind, p), p.p)}</td>${cols.map(c => `<td>${esc(p.v[c] ? p.v[c][1] : "–")}</td>`).join("")}</tr>`).join("")}</tbody></table></div>`; };
  const miss = D.missing[t];
  h.innerHTML = `${chips}<h1>${esc(tn(t))}</h1>
    <p class="lead">${esc(r ? x.t_res(D.year, f1(f.med), r.W, r.rank) : x.t_for(D.year, f1(f.med), r80[0], r80[1]))}${r ? `${LANG === "en" ? " " : ""}${esc(L.within(r.W, r.r80) ? x.t_in : x.t_out(r80[0], r80[1]))}` : ""}</p>
    <div class="stage3"></div>
    ${r ? whyTeam(t) : ""}
    <section><h2>${esc(x.prob_h)}</h2><div class="three">${[f.p1, f.p3, f.p6].map((p, i) => `<div class="card pb"><span>${esc(x.prob[i])}</span><span class="big">${esc(pct(p))}</span><i><b style="width:${(100 * p).toFixed(1)}%"></b></i>${r ? `<span class="${happened[i] ? "yes" : "muted"} small">${esc(happened[i] ? x.yes : x.no)}</span>` : ""}</div>`).join("")}</div></section>
    <section><h2>${esc(x.t_hist)}</h2><div class="card">${key(true, x.key_med, line.some(p => p.real))}${ranges(line.map(p => ({ html: `<b>${p.y}</b>`, r80: p.real && p.real.r80, r95: p.real && p.real.r95, med: p.q.pred, act: p.q.W, note: `<b>${esc(x.wins(p.q.W))}</b> <span class="muted">${esc(sg(p.q.W - p.q.pred))}</span>` })), dom)}<p class="muted small">${esc(x.t_hist_n)}</p></div>
    <details><summary>${esc(x.t_table)}</summary><div class="wide"><table class="t"><thead><tr>${["year", "rank", "wl", "pred", "diff", "rs", "ra", "pyth"].map(k => `<th>${esc(x.th[k])}</th>`).join("")}</tr></thead><tbody>${past.map(p => `<tr><td>${p.y}</td><td>${p.q.rank}</td><td>${p.q.W}–${p.q.L}</td><td>${p.q.pred == null ? "–" : f1(p.q.pred)}</td><td>${p.q.pred == null ? "–" : esc(sg(p.q.W - p.q.pred))}</td><td>${p.q.rs == null ? "–" : p.q.rs}</td><td>${p.q.ra == null ? "–" : p.q.ra}</td><td>${p.q.pyth == null ? "–" : f1(p.q.pyth)}</td></tr>`).join("")}</tbody></table></div></details></section>
    <section><h2>${esc(x.t_bat(D.year))}</h2>${mini("h", ["main", "AVG", "HR", "RBI", "PA"], "PA")}<p>${link(`#players/bat?team=${encodeURIComponent(t)}`, x.t_all)}</p></section>
    <section><h2>${esc(x.t_pit(D.year))}</h2>${mini("p", ["main", "SO", "WHIP", "IP"], "IP")}<p>${link(`#players/pit?team=${encodeURIComponent(t)}`, `${x.t_all}（${x.seg.pit}）`)}　${link(`#players/rel?team=${encodeURIComponent(t)}`, `${x.t_all}（${x.seg.rel}）`)}</p></section>
    ${miss.length ? `<details><summary>${esc(x.miss_pl(miss.length))}</summary><p class="ink2 small">${esc(x.miss_pl_n)}</p><p>${miss.map(m => `${esc(m.name)}<span class="muted small">（${esc(x.kind[m.kind === "foreign" ? "foreign" : "rookie"])}）</span>`).join(LANG === "ja" ? "、" : ", ")}</p></details>` : ""}`;
  const ys = line.slice().reverse().map((p, i) => ({ name: String(p.y), color: TEAM_C[t], med: p.q.pred, r80: p.real ? p.real.r80 : null, act: p.q.W, from: i, to: i, href: `#past/${p.y}`, top: p.q.rank === 1 ? "🏆" : "", cls: p.real && !L.within(p.real.W, p.real.r80) ? "miss" : "" }));
  if (!res) ys.push({ name: String(D.year), color: TEAM_C[t], med: f.med, r80: f.r80, act: null, from: ys.length, to: ys.length, href: "#result", top: "", cls: "" });
  stage(h.querySelector(".stage3"), [ys], x.say3, "", null, [t]);
}

// ---------- players ----------
const COLS = { h: ["main", "wRC+", "AVG", "HR", "RBI", "OBP", "SLG", "SB", "H", "BB", "SO", "PA", "wOBA", "wRAA", "OPS"], p: ["main", "FIP", "WHIP", "SO", "W", "SV", "IP", "K_pct", "BB_pct", "K_BB_pct", "K9", "BB9", "HR9", "ERA"] };
const LIST = { bat: ["AVG", "HR", "RBI"], pit: ["SO", "WHIP", "IP"], rel: ["SO", "WHIP", "IP"] };
const colName = (kind, c) => (c === "main" ? X().col[`main_${kind}`] : c === "SO" && kind === "p" ? X().so_p : X().col[c]);
const num3 = n => n.toFixed(3).replace(/^0/, "");
const pid = p => `${p.fz}.${p.team}`;
const pHref = (kind, p) => { const g = L.group(kind, p); return `#players/${kind === "h" ? "bat" : g === "s" ? "pit" : "rel"}?p=${encodeURIComponent(pid(p))}`; };
const query = q => Object.keys(q).filter(k => q[k]).map(k => `${k}=${encodeURIComponent(q[k])}`).join("&");
function detail(kind, p) {
  const x = X(), all = D[kind], g = L.group(kind, p), pl = L.place(all, kind, p, "main"), pool = all.filter(q => L.group(kind, q) === (g || (kind === "h" ? "h" : "r")));
  const f = n => (kind === "h" ? num3(n) : n.toFixed(2));
  return `<div class="det"><p class="big"><small>${esc(x.d_main[kind])}</small> ${esc(p.v.main[1])}</p>
    <p>${p.age ? `${esc(x.age(p.age))}${LANG === "ja" ? "。" : ". "}` : ""}${esc(pl ? x.d_place[g](pl.rank, pl.n) : x.d_few)}</p>${strip(pool, { main: p.v.main[0], ci: p.ci }, kind)}
    <p class="muted small">${esc(x.d_dots)}${LANG === "ja" ? "。" : ". "}${p.ci ? esc(x.d_strip) : ""}</p>
    <p class="ink2">${p.ci ? `${esc(x.d_range(f(p.ci[1]), f(p.ci[2])))}${LANG === "en" ? " " : ""}${D.year === 2026 ? esc(x.d_wide[kind]) : ""}` : esc(x.d_norange)}</p>${p.dy < 3 ? `<p class="hot">${esc(x.d_yr[p.dy])}</p>` : ""}
    <dl class="st">${COLS[kind].slice(1).filter(c => p.v[c]).map(c => { const q = L.place(all, kind, p, c); return `<div><dt>${esc(colName(kind, c))}</dt><dd>${esc(p.v[c][1])}</dd>${q && !["PA", "IP"].includes(c) ? `<small>${esc(x.place(q.rank, q.n))}</small>` : ""}</div>`; }).join("")}</dl></div>`;
}
function pagePlayers(h, arg, q) {
  const x = X(), seg = Object.hasOwn(x.seg, arg) ? arg : "bat", kind = seg === "bat" ? "h" : "p", cols = COLS[kind], sort = cols.includes(q.sort) ? q.sort : "main";
  const st = { team: D.teams.order.includes(q.team) ? q.team : "", q: q.q || "", sort, p: q.p || "" };
  h.innerHTML = `<h1>${esc(x.p_h)}</h1><p class="lead">${esc(x.p_lead(D.year))}</p>
    <div class="seg" id="seg">${Object.keys(x.seg).map(k => `<a href="#players/${k}${st.team ? `?team=${encodeURIComponent(st.team)}` : ""}" class="${k === seg ? "on" : ""}">${esc(x.seg[k])}</a>`).join("")}</div>
    <div class="flt"><label>${esc(x.q)}<input type="search" id="q" value="${esc(st.q)}" placeholder="${esc(x.q_ph[seg])}" autocomplete="off"></label>
      <label>${esc(x.th.team)}<select id="ft"><option value="">${esc(x.all_teams)}</option>${D.teams.order.map(t => `<option value="${esc(t)}"${t === st.team ? " selected" : ""}>${esc(tn(t))}</option>`).join("")}</select></label>
      ${seg === "new" ? "" : `<label>${esc(x.sort)}<select id="fs">${cols.map(c => `<option value="${esc(c)}"${c === sort ? " selected" : ""}>${esc(colName(kind, c))}</option>`).join("")}</select></label>`}</div>
    <p class="muted small" id="pool"></p><div id="list"></div>`;
  const list = $("#list");
  const save = () => history.replaceState(null, "", `#players/${seg}${query({ team: st.team, q: st.q, sort: st.sort === "main" ? "" : st.sort, p: st.p }) ? "?" : ""}${query({ team: st.team, q: st.q, sort: st.sort === "main" ? "" : st.sort, p: st.p })}`);
  function draw() {
    const fz = L.fuzzy(st.q, D.variant), match = p => (!st.team || p.team === st.team) && (!fz || p.fz.includes(fz));
    if (seg === "new") {
      const rows = D.first.filter(match);
      $("#pool").textContent = x.pool.new;
      list.innerHTML = rows.length ? `<div class="two cards">${rows.map(p => `<div class="card"><h3>${esc(p.p)} <span class="muted small">${esc(tn(p.team))}　${esc(x.new_k[p.kind])}</span></h3><p class="big"><small>${esc(x.d_main[p.kind])}</small> ${esc(p.main[1])}</p>${strip(D[p.kind].filter(z => ["h", "s"].includes(L.group(p.kind, z))), { main: p.main[0], ci: p.ci }, p.kind)}<p class="ink2 small">${p.ci ? esc(x.d_range(...[p.ci[1], p.ci[2]].map(n => (p.kind === "h" ? num3(n) : n.toFixed(2))))) : ""} ${esc(x.new_prev[p.kind](p.origin, p.prev))}</p></div>`).join("")}</div><p class="muted small">${esc(x.d_strip)}</p>` : `<p>${esc(x.none)}</p>`;
      return;
    }
    const g = { bat: "h", pit: "s", rel: "r" }[seg], sel = st.p && D[kind].find(p => pid(p) === st.p);
    // a name search looks at everyone; otherwise only the regulars of the group
    const rows = L.sorted(D[kind].filter(p => match(p) && (fz || L.group(kind, p) === g)), kind, st.sort);
    if (sel && !rows.slice(0, SHOWN).includes(sel)) { const i = rows.indexOf(sel); if (i >= 0) SHOWN = i + 1; else rows.unshift(sel); }
    const extra = LIST[seg].filter(c => c !== st.sort), first = st.sort, vis = rows.slice(0, SHOWN);
    $("#pool").textContent = `${fz ? x.few : x.pool[seg]}${LANG === "ja" ? "　" : " · "}${x.n_shown(vis.length, rows.length)}`;
    list.innerHTML = !rows.length ? `<p>${esc(x.none)}</p>` : `<div class="pl hd small muted"><span></span><span>${esc(x.th.name)}</span><span>${esc(colName(kind, first))}</span>${extra.map((c, i) => `<span class="x${i}">${esc(colName(kind, c))}</span>`).join("")}</div>${vis.map((p, i) => { const on = p === sel; return `<div class="${on ? "row on" : "row"}"><button type="button" class="pl" data-p="${esc(pid(p))}" aria-expanded="${on}"><span class="muted">${i + 1}</span><span><b>${esc(p.p)}</b> <small class="muted">${esc(tn(p.team))}</small></span><strong>${esc(p.v[first][1])}</strong>${extra.map((c, j) => `<span class="x${j}">${esc(p.v[c] ? p.v[c][1] : "–")}</span>`).join("")}</button>${on ? detail(kind, p) : ""}</div>`; }).join("")}${rows.length > vis.length ? `<p><button type="button" class="b" id="more">${esc(x.more)}</button></p>` : ""}`;
    list.querySelectorAll("[data-p]").forEach(b => b.addEventListener("click", () => {
      st.p = st.p === b.dataset.p ? "" : b.dataset.p; save(); draw();
      const n = [...list.querySelectorAll("[data-p]")].find(e => e.dataset.p === b.dataset.p); n.focus({ preventScroll: true }); if (n.getBoundingClientRect().top < 0) n.scrollIntoView();
    }));
    const m = $("#more"); if (m) m.addEventListener("click", () => { const k = SHOWN; SHOWN += 50; draw(); list.querySelectorAll("[data-p]")[k].focus(); });
  }
  SHOWN = 30; draw();
  $("#q").addEventListener("input", e => { st.q = e.target.value.trim(); st.p = ""; SHOWN = 30; save(); draw(); });
  $("#ft").addEventListener("change", e => { st.team = e.target.value; st.p = ""; SHOWN = 30; save(); draw(); document.querySelectorAll("#seg a").forEach((a, i) => { a.href = `#players/${Object.keys(x.seg)[i]}${st.team ? `?team=${encodeURIComponent(st.team)}` : ""}`; }); });
  if ($("#fs")) $("#fs").addEventListener("change", e => { st.sort = e.target.value; SHOWN = 30; save(); draw(); });
  if (st.p && list.querySelector(".row.on")) list.querySelector(".row.on").scrollIntoView({ block: "center" });
}

// ---------- past seasons ----------
function pagePast(h, arg) {
  const x = X(), ys = [...new Set([...Object.keys(D.hist), ...Object.keys(D.results)])].map(Number).sort((a, b) => b - a), y = ys.includes(+arg) ? +arg : ys.find(q => D.hist[q]);
  const res = D.results[y], rows = res ? res.teams.map(t => Object.assign({ pred: t.med }, t)) : D.hist[y], m = L.seasonMiss(rows), val = r => (r.pred == null ? r.pyth : r.pred);
  const dom = domain(rows.flatMap(r => [r.W, val(r), ...(r.r95 || [])]));
  const all = ys.map(q => ({ q, v: L.seasonMiss(D.results[q] ? D.results[q].teams.map(t => ({ W: t.W, pred: t.med })) : D.hist[q]) })).filter(r => r.v != null);
  h.innerHTML = `<h1>${esc(x.past_h)}</h1><div class="chips">${ys.slice().reverse().map(q => link(`#past/${q}`, q, q === y ? "b on" : "b")).join("")}</div>
    <p class="lead">${esc(m == null ? x.past_p(y) : x.past_m(y, f1(m)))}</p>${m == null ? "" : `<p class="ink2 small">${esc(res ? x.past_real(y) : x.past_n)}</p>`}
    <div class="stage3"></div><section>${key(true, m == null ? x.past_key : x.key_med, !!res)}<div class="two">${L.LGS.map(l => `<div class="card"><h3>${esc(x.lg[l])}</h3>${ranges(rows.filter(r => r.lg === l).map(r => ({ html: `<b class="rk">${r.rank}</b>${tlink(r.team)}`, r80: r.r80, r95: r.r95, med: val(r), act: r.W, note: `<b>${esc(x.wins(r.W))}</b> <span class="muted">${esc(sg(r.W - val(r)))}</span>` })), dom)}</div>`).join("")}</div></section>
    <section><h2>${esc(x.past_all)}</h2><div class="card">${bars(all.map(r => ({ html: link(`#past/${r.q}`, r.q), v: r.v, on: r.q === y })), f1)}<p class="muted small">${esc(x.past_all_n)}${LANG === "en" ? " " : ""}${esc(Object.keys(D.results).map(q => x.past_real(q)).join(" "))}</p></div></section>`;
  stage(h.querySelector(".stage3"), L.LGS.map(l => league3(rows.filter(r => r.lg === l).map(r => ({ ...r, med: val(r) })), true)), m == null ? [x.say3p, x.say3[1], x.say3[2]] : x.say3, m == null ? x.say3p : "");
}
function pageHow(h) {
  const x = X();
  h.innerHTML = `<h1>${esc(x.how_h)}</h1><p class="lead">${esc(x.own)}</p>${x.how.map(([a, b]) => `<section><h2>${esc(a)}</h2><p>${esc(b)}</p></section>`).join("")}
    <section><h2>${esc(x.lim_h)}</h2><ul>${x.lim.map(s => `<li>${esc(s)}</li>`).join("")}</ul></section>
    <section><h2>${esc(x.gl_h)}</h2><dl class="gl">${x.gl.map(([a, b]) => `<dt>${esc(a)}</dt><dd>${esc(b)}</dd>`).join("")}</dl></section><p>${link(`${GH}#readme`, x.detail_l)}</p>`;
}

// ---------- shell ----------
const PAGES = { result: pageResult, team: pageTeam, players: pagePlayers, past: pagePast, how: pageHow };
// addresses of the site before December 2026
const OLD = { top: "result", standings: "result", sim: "result", wpct: "team", hrank: "players/bat", hitter: "players/bat", prank: "players/pit", pitcher: "players/pit", foreign: "players/new" };
const dec = s => { try { return decodeURIComponent(s); } catch (e) { return ""; } };
function parse() {
  let [path, qs] = location.hash.replace(/^#/, "").split("?");
  const q = {};
  for (const kv of (qs || "").split("&")) { const i = kv.indexOf("="); if (i > 0) q[dec(kv.slice(0, i))] = dec(kv.slice(i + 1)); }
  if (Object.hasOwn(OLD, path)) { if (path === "wpct" || path === "top") { if (q.team) path = `team/${encodeURIComponent(q.team)}`; else path = OLD[path]; } else path = OLD[path]; if (q.sort) delete q.sort; }
  const [page, arg] = path.split("/");
  return { page: Object.hasOwn(PAGES, page) ? page : "result", arg: dec(arg || ""), q };
}
function render() {
  const x = X(), { page, arg, q } = parse();
  document.documentElement.lang = LANG; document.title = x.title; $("#title").textContent = x.title;
  document.querySelectorAll(".lang button").forEach(b => { b.classList.toggle("on", b.dataset.lang === LANG); b.setAttribute("aria-pressed", b.dataset.lang === LANG); });
  $("#nav").innerHTML = Object.keys(PAGES).map(p => `<a href="#${p}"${p === page ? ' class="on" aria-current="page"' : ""}>${esc(p === "result" ? (resYear() ? x.nav.result : x.nav.forecast(D.year)) : x.nav[p])}</a>`).join("");
  $("#footer").innerHTML = `<p>${x.credit}</p><p>${link(GH, x.code)}　Code MIT</p>`;
  const h = document.createElement("article"); $("#app").replaceChildren(h);
  PAGES[page](h, arg, q);
}
document.querySelectorAll(".lang button").forEach(b => b.addEventListener("click", () => {
  LANG = b.dataset.lang; try { localStorage.setItem("npb_lang", LANG); } catch (e) { /* storage blocked */ }
  if (D) render(); else load();
  document.querySelector(".lang button:not(.on)").focus(); // the button that was pressed is gone
}));
let last = "";
const jump = () => { const e = parse().q.fix && $("#fix"); if (e) e.scrollIntoView(); }; // the link "see how" on the first page and on the team pages
window.addEventListener("hashchange", () => { if (!D) return; const p = parse().page; render(); if (p !== "past" || last !== "past") window.scrollTo(0, 0); last = p; jump(); });
async function load() {
  $("#app").innerHTML = `<p class="muted">${esc(X().loading)}</p>`;
  try {
    const r = await fetch("data.json"); if (!r.ok) throw new Error(`HTTP ${r.status}`);
    D = await r.json();
  } catch (e) {
    $("#app").innerHTML = `<div class="alert">${esc(X().failed)} <button type="button" class="b" id="retry">${esc(X().retry)}</button></div>`; $("#retry").addEventListener("click", load); return;
  }
  last = parse().page; render(); jump();
}
load();
