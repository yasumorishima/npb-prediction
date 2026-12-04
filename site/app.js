/* NPB成績予測 — static site (GitHub Pages).
 * Every number is computed ahead of time by site_build/build.py from the
 * Streamlit app's own functions (streamlit_app.py; tests/test_site_data.py)
 * and only looked up here. Data: data.json. */
"use strict";

let D = null;
let LANG = "ja";
try { const s = localStorage.getItem("npb_lang"); if (s === "ja" || s === "en") LANG = s; } catch (e) { /* no storage */ }

const PAGES = ["page_top", "page_standings", "page_team_sim", "page_hitter_rank", "page_pitcher_rank",
  "page_team_wpct", "page_hitter", "page_pitcher", "page_foreign"];
const ROUTE = { page_top: "top", page_standings: "standings", page_team_sim: "sim", page_hitter_rank: "hrank",
  page_pitcher_rank: "prank", page_team_wpct: "wpct", page_hitter: "hitter", page_pitcher: "pitcher", page_foreign: "foreign" };
const MEDALS = ["🥇", "🥈", "🥉"];
const RANK_MEDAL = { 1: "👑", 2: "🥈", 3: "🥉" };
const RANK_BORDER = { 1: "#ffd700", 2: "#c0c0c0", 3: "#cd7f32" };
const PLOT_CFG = { staticPlot: true, responsive: true, displayModeBar: false };

// ---------- helpers ----------
function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
function t(k) { const v = D.i18n.t[LANG][k]; return v == null ? (D.i18n.t.ja[k] == null ? k : D.i18n.t.ja[k]) : v; }
/** Text as HTML: Markdown strings were rendered at build time (same as st.markdown). */
function h(k) { const v = D.i18n.h[LANG][k]; return v != null ? v : esc(t(k)); }
function fmt(s, o) { return String(s).replace(/\{(\w+)\}/g, (m, k) => (k in o ? o[k] : m)); }
function teamDisp(tm) { return LANG === "en" ? (D.i18n.team_en[tm] || tm) : tm; }
function glow(tm) { return D.teams.glow[tm] || "#00e5ff"; }
function rgba(hex, a) {
  const r = parseInt(hex.slice(1, 3), 16), g = parseInt(hex.slice(3, 5), 16), b = parseInt(hex.slice(5, 7), 16);
  return `rgba(${r},${g},${b},${a})`;
}
function fuzzy(s) {
  let o = String(s).replace(/ /g, "").replace(/　/g, "");
  const [from, to] = D.variant;
  let r = "";
  for (const c of o) { const i = from.indexOf(c); r += i >= 0 ? to[i] : c; }
  return r;
}
function el(html) { const d = document.createElement("div"); d.innerHTML = html; return d; }
function warn(html) { return `<div class="box warn">${html}</div>`; }
function info(html) { return `<div class="box info">${html}</div>`; }
function err(html) { return `<div class="box err">${html}</div>`; }
function cap(html) { return `<div class="caption">${html}</div>`; }
function det(summary, body, open) { return `<details${open ? " open" : ""}><summary>${summary}</summary><div>${body}</div></details>`; }
function table(tb, leftCols) {
  if (!tb) return "";
  const left = new Set(leftCols || [0]);
  let s = '<div class="tablewrap"><table class="dt"><thead><tr><th></th>';
  tb.cols.forEach((c, i) => { s += `<th class="${left.has(i) ? "l" : ""}">${esc(c)}</th>`; });
  s += "</tr></thead><tbody>";
  tb.rows.forEach((r, j) => {
    s += `<tr><td class="muted">${j + 1}</td>`;
    r.forEach((v, i) => { s += `<td class="${left.has(i) ? "l" : ""}">${esc(v)}</td>`; });
    s += "</tr>";
  });
  return s + "</tbody></table></div>";
}
/** st.metric: value + coloured delta (inverse = lower is better). */
function metric(label, value, delta, inverse, desc) {
  let cls = "flat", arrow = "";
  const d = String(delta || "");
  // like st.metric: a delta starting with "-" points down, anything else up
  const sign = d.trim().startsWith("-") ? -1 : 1;
  if (delta != null && delta !== "") {
    arrow = sign < 0 ? "↓ " : "↑ ";
    cls = (inverse ? sign < 0 : sign > 0) ? "up" : "down";
  }
  return `<div class="metric"><div class="ml">${esc(label)}</div><div class="mv">${esc(value)}</div>` +
    (delta != null && delta !== "" ? `<div class="md ${cls}">${arrow}${esc(d)}</div>` : "") +
    (desc ? `<div class="desc">${desc}</div>` : "") + "</div>";
}
function plot(div, traces, layout) {
  if (!window.Plotly) { div.textContent = "(chart library not loaded)"; return; }
  const base = { paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { color: "#e0e0e0" } };
  Plotly.newPlot(div, traces, Object.assign(base, layout), PLOT_CFG);
}
function chartDiv(host) { const d = document.createElement("div"); d.className = "chart"; host.appendChild(d); return d; }

// ---------- cards (render_hitter_card / render_pitcher_card) ----------
function badge(dy) {
  if (dy === 1) return `<span style="color:#ff9944;font-size:10px;background:#2a1500;padding:1px 5px;border-radius:3px;margin-left:5px;">${esc(fmt(t("data_years_badge"), { n: 1 }))}</span>`;
  if (dy === 2) return `<span style="color:#ffcc44;font-size:10px;background:#2a2000;padding:1px 5px;border-radius:3px;margin-left:5px;">${esc(fmt(t("data_years_badge"), { n: 2 }))}</span>`;
  return "";
}
function card(r) {
  const g = glow(r.team);
  let bars = "";
  for (const b of r.bars) {
    const [lja, len, pct, avg, disp, color] = b;
    bars += `<div style="display:flex;align-items:center;margin:4px 0;gap:8px;">
      <span style="width:60px;font-size:13px;color:#aaa;">${esc(LANG === "en" ? len : lja)}</span>
      <div style="flex:1;height:16px;background:#1a1a2e;border-radius:8px;overflow:hidden;position:relative;">
        <div style="width:${pct}%;height:100%;background:linear-gradient(90deg,${color},${color}88);border-radius:8px;"></div>
        ${avg == null ? "" : `<div style="position:absolute;left:${avg}%;top:0;width:2px;height:100%;background:#fff;opacity:0.5;"></div>`}
      </div>
      <span style="width:50px;text-align:right;font-size:13px;font-weight:bold;color:#e0e0e0;">${esc(disp)}</span>
    </div>`;
  }
  return `<div style="background:linear-gradient(135deg,#0d0d24,#1a1a3a);border:1px solid ${g}44;border-radius:12px;padding:16px;margin:8px 0;box-shadow:0 0 15px ${g}22;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:10px;gap:8px;">
      <div><span style="color:#e0e0e0;font-size:18px;font-weight:bold;">${esc(r.p)}</span>${badge(r.dy)}</div>
      <span style="color:${g};font-size:12px;border:1px solid ${g}66;padding:2px 8px;border-radius:4px;white-space:nowrap;">${esc(teamDisp(r.team))}</span>
    </div>${bars}
    <div style="text-align:right;margin-top:4px;"><span style="color:#888;font-size:10px;">▏${esc(t("avg_legend"))}</span></div>
  </div>`;
}
function radarChart(host, r, kind) {
  const fr = D.radar[kind];
  const theta = fr["theta_" + LANG];
  const color = glow(r.team);
  plot(chartDiv(host), [
    { type: "scatterpolar", r: fr.avg.concat([fr.avg[0]]), theta: theta.concat([theta[0]]), fill: "none",
      line: { color: "#ffffff", width: 1, dash: "dash" }, name: fr["avg_name_" + LANG] },
    { type: "scatterpolar", r: r.radar.concat([r.radar[0]]), theta: theta.concat([theta[0]]), fill: "toself",
      fillcolor: rgba(color, 0.15), line: { color: color, width: 2 }, name: r.p },
  ], {
    polar: { bgcolor: "#0d0d24", radialaxis: { visible: true, range: [0, 100], showticklabels: false, gridcolor: "#333" },
      angularaxis: { gridcolor: "#333", linecolor: "#444" } },
    showlegend: true, legend: { orientation: "h", y: -0.05, font: { size: 10, color: "#aaa" } },
    height: 320, margin: { l: 30, r: 30, t: 30, b: 40 }, title: { text: r.p, font: { size: 14, color: "#e0e0e0" } },
  });
}
/** _render_ci_bar: ci = [lo95, lo80, hi80, hi95]. */
function ciBar(host, central, ci, label, color, invert) {
  const [lo95, lo80, hi80, hi95] = ci;
  const f3 = x => x.toFixed(3);
  plot(chartDiv(host), [
    { type: "bar", y: [label], x: [hi95 - lo95], base: [lo95], orientation: "h", name: t("ci_95"), marker: { color: color + "33" },
      hovertemplate: `95% CI: ${f3(lo95)} – ${f3(hi95)}<extra></extra>` },
    { type: "bar", y: [label], x: [hi80 - lo80], base: [lo80], orientation: "h", name: t("ci_80"), marker: { color: color + "88" },
      hovertemplate: `80% CI: ${f3(lo80)} – ${f3(hi80)}<extra></extra>` },
    { type: "scatter", x: [central], y: [label], mode: "markers", marker: { size: 14, color: color, symbol: "diamond" },
      name: `${label} = ${f3(central)}` },
  ], {
    height: 120, barmode: "overlay", font: { color: "#e0e0e0", size: 12 },
    xaxis: { gridcolor: "#333", title: { text: label }, autorange: invert ? "reversed" : true },
    yaxis: { visible: false }, legend: { orientation: "h", y: 1.15, font: { size: 11, color: "#aaa" } },
    margin: { l: 10, r: 10, t: 30, b: 30 },
  });
}

// ---------- pages ----------
function pageTop(host, q) {
  host.innerHTML = `<div style="text-align:center;padding:10px 0;"><h2 style="color:#00e5ff;margin:0;">${esc(t("top_title"))}</h2>
    <p style="color:#888;font-size:14px;margin:4px 0;">${esc(t("top_subtitle"))}</p></div>` +
    warn(h("top_warning")) +
    det(esc(t("glossary")), `<p><strong>${esc(t("top_glossary_batters"))}</strong></p><ul class="plain">` +
      ["glossary_ops", "glossary_woba", "glossary_wrcplus"].map(k => `<li>${h(k)}</li>`).join("") +
      `</ul><p><strong>${esc(t("top_glossary_pitchers"))}</strong></p><ul class="plain">` +
      ["glossary_era", "glossary_whip", "fip_value_desc", "k_pct_desc", "bb_pct_desc", "k_bb_pct_desc", "k9_desc", "bb9_desc", "hr9_desc"]
        .map(k => `<li>${h(k)}</li>`).join("") + "</ul>");
  const sel = q.team && D.teams.order.includes(q.team) ? q.team : null;
  const btn = (tm) => `<a class="btn ${sel === tm ? "on" : ""}" href="#top?team=${encodeURIComponent(tm)}" style="text-align:center;text-decoration:none;display:flex;align-items:center;justify-content:center;">${esc(teamDisp(tm))}</a>`;
  host.appendChild(el(`<div style="margin:8px 0;"><a class="btn ${sel ? "" : "on"}" href="#top" style="text-decoration:none;display:inline-flex;align-items:center;">${esc(t("btn_all_top3"))}</a></div>
    <div class="lglabel">${esc(t("central_league"))}</div><div class="teamgrid">${D.teams.central.map(btn).join("")}</div>
    <div class="lglabel">${esc(t("pacific_league"))}</div><div class="teamgrid">${D.teams.pacific.map(btn).join("")}</div>`));

  if (sel) {
    const e = D.top.team[sel];
    const td = teamDisp(sel);
    let s = `<h3>${esc(fmt(t("team_batters_title"), { team: td }))}</h3>` + cap(h("batter_pred_caption"));
    const ht = e["h_" + LANG];
    s += ht ? table(ht) + (e.h_legend ? cap(h("data_years_legend")) : "") + det(esc(t("how_to_read")), h("batter_stats_help"))
      : info(esc(fmt(t("no_data_pa"), { team: td })));
    s += `<h3>${esc(fmt(t("team_pitchers_title"), { team: td }))}</h3>` + cap(h("pitcher_pred_caption"));
    const pt = e["p_" + LANG];
    s += pt ? table(pt) + (e.p_legend ? cap(h("data_years_legend")) : "") + det(esc(t("how_to_read")), h("pitcher_stats_help"))
      : info(esc(fmt(t("no_data_ip"), { team: td })));
    if (e.missing.length) {
      const items = e.missing.map(m => `<li><strong>${esc(m.name)}</strong> — ${esc(t(m.kind === "foreign" ? "foreign_player" : "rookie_no_data"))}（${esc(t("wraa_zero_note"))}）</li>`).join("");
      s += det(esc(fmt(t("missing_expander_team"), { team: td, n: e.missing.length })), cap(h("missing_caption_team")) + `<ul class="plain">${items}</ul>`);
    }
    host.appendChild(el(s));
    return;
  }
  const section = (titleKey, capKey, idxs, list, kind) => {
    host.appendChild(el(`<h3>${esc(t(titleKey))}</h3>` + cap(h(capKey))));
    idxs.forEach((i, n) => {
      const r = list[i];
      host.appendChild(el(`<div class="medal">${MEDALS[n]}</div>` + card(r)));
      radarChart(host, r, kind);
    });
  };
  section("top3_batters", "top3_batters_caption", D.top.h3, D.hitters, "h");
  section("top3_pitchers", "top3_pitchers_caption", D.top.p3, D.pitchers, "p");
  section("top3_relievers", "top3_relievers_caption", D.top.r3, D.pitchers, "p");
}

function searchPage(host, q, kind) {
  const list = kind === "h" ? D.hitters : D.pitchers;
  const quick = kind === "h" ? D.quick.h : D.quick.p;
  const route = kind === "h" ? "hitter" : "pitcher";
  const name = q.q || "";
  host.innerHTML = `<h3>${esc(t(kind === "h" ? "hitter_pred_title" : "pitcher_pred_title"))}</h3>
    <div class="quick">${quick.map(n => `<a class="btn ${n === name ? "on" : ""}" style="text-align:center;text-decoration:none;" href="#${route}?q=${encodeURIComponent(n)}">${esc(n)}</a>`).join("")}</div>
    <div class="row"><label>${esc(t("search_by_name"))}<input type="text" id="search" value="${esc(name)}" placeholder="${esc(t(kind === "h" ? "search_hint_hitter" : "search_hint_pitcher"))}"></label></div>
    <div id="results"></div>`;
  const inp = host.querySelector("#search");
  inp.addEventListener("change", () => { location.hash = `#${route}?q=${encodeURIComponent(inp.value.trim())}`; });
  const out = host.querySelector("#results");
  if (!name) { out.innerHTML = info(esc(t("search_prompt_btn"))); return; }
  const qf = fuzzy(name.replace(/　/g, " ").trim());
  const hits = list.filter(r => r.fz.includes(qf));
  if (!hits.length) { out.innerHTML = warn(esc(fmt(t("no_player_found"), { name: name }))); return; }
  for (const r of hits) {
    if (r.dy === 1) out.appendChild(el(warn(esc(t("data_years_note_1")))));
    else if (r.dy === 2) out.appendChild(el(warn(esc(t("data_years_note_2")))));
    out.appendChild(el(card(r)));
    radarChart(out, r, kind);
    if (kind === "h") hitterDetail(out, r); else pitcherDetail(out, r);
    out.appendChild(el("<hr>"));
  }
}
function bayesBlock(host, r, kind) {
  const b = r.m.bayes;
  host.appendChild(el(`<p><strong>${esc(t("bayes_pred_title"))}</strong></p>` +
    metric(t(kind === "h" ? "bayes_ops_label" : "bayes_era_label"), b.v, `${b.d} vs Marcel ${b.marcel}`, kind === "p")));
  if (b.ci) ciBar(host, b.c, b.ci, kind === "h" ? "OPS" : "ERA", glow(r.team), kind === "p");
  let s = "";
  if (b.method === "bma") s += cap("📊 " + h("bayes_method_bma"));
  else if (b.method === "marcel") s += cap("📋 " + h("bayes_method_marcel"));
  host.appendChild(el(s + cap(h("bayes_note"))));
}
function stanBlock(host, r) {
  host.appendChild(el(`<p><strong>${esc(t("stan_correction"))}</strong></p><p>${esc(r.m.stan).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")}</p>` + cap(h("stan_note"))));
}
function hitterDetail(host, r) {
  const m = r.m;
  if (!m) return;
  const avg = t("avg_short");
  host.appendChild(el(`<div class="metrics">` +
    metric("wOBA", m.woba, `${m.woba_d} vs ${avg}`, false, h("woba_value_desc")) +
    metric("wRC+", m.wrc, `${m.wrc_d} vs 100`, false, h("wrcplus_value_desc")) + `</div>` +
    `<div class="metrics">` + metric("wRAA", m.wraa, m.wraa_pos ? t("above_avg") : t("below_avg"), false, h("wraa_value_desc")) + `</div>`));
  if (m.bayes) bayesBlock(host, r, "h"); else if (m.stan) stanBlock(host, r);
  host.appendChild(el(det(esc(t("formula_hitter")), h("formula_hitter_content"))));
}
function pitcherDetail(host, r) {
  const m = r.m, avg = t("avg_short");
  let s = "";
  if (m.fip || m.k) {
    s += `<div class="metrics">`;
    if (m.fip) s += metric("FIP", m.fip[0], `${m.fip[1]} vs ${avg}`, true, h("fip_value_desc"));
    if (m.k) {
      s += metric("K%", m.k[0], `${m.k[1]} vs ${avg}`, false, h("k_pct_desc"));
      s += metric("BB%", m.bb[0], `${m.bb[1]} vs ${avg}`, true, h("bb_pct_desc"));
      s += metric("K-BB%", m.kbb[0], `${m.kbb[1]} vs ${avg}`, false, h("k_bb_pct_desc"));
    }
    s += `</div>`;
  }
  if (m.k9) {
    s += `<div class="metrics">` + metric("K/9", m.k9[0], `${m.k9[1]} vs ${avg}`, false, h("k9_desc")) +
      metric("BB/9", m.bb9[0], `${m.bb9[1]} vs ${avg}`, true, h("bb9_desc")) +
      metric("HR/9", m.hr9[0], `${m.hr9[1]} vs ${avg}`, true, h("hr9_desc")) + `</div>`;
  }
  host.appendChild(el(s));
  if (m.bayes) bayesBlock(host, r, "p"); else if (m.stan) stanBlock(host, r);
  host.appendChild(el(det(esc(t("formula_pitcher")), h("formula_pitcher_content"))));
}

function leaderCard(rank, r, val) {
  const medal = RANK_MEDAL[rank] || "", border = RANK_BORDER[rank] || "#333";
  return `<div style="display:flex;align-items:center;gap:8px;padding:8px 12px;margin:4px 0;background:#0d0d24;border:1px solid ${border}88;border-radius:8px;">
    <span style="min-width:24px;font-size:16px;text-align:center;">${medal || rank}</span>
    <span style="flex:1;color:#e0e0e0;font-weight:bold;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${esc(r.p)}${badge(r.dy)}</span>
    <span style="color:#888;font-size:12px;white-space:nowrap;">${esc(teamDisp(r.team))}</span>
    <span style="min-width:50px;text-align:right;color:#00e5ff;font-size:16px;font-weight:bold;">${esc(val)}</span></div>`;
}
function rankPage(host, q, kind) {
  const R = D.rank[kind], list = kind === "h" ? D.hitters : D.pitchers;
  const route = kind === "h" ? "hrank" : "prank";
  const labels = R.labels[LANG];
  const n = Math.max(5, Math.min(50, parseInt(q.n, 10) || 20));
  const sort = labels.some(l => l[1] === q.sort) ? q.sort : labels[0][1];
  host.innerHTML = `<h3>${esc(t(kind === "h" ? "hitter_rank_title" : "pitcher_rank_title"))}</h3>
    <div class="row"><label>${esc(t("show_n"))}: <b id="nval">${n}</b><input type="range" id="n" min="5" max="50" step="1" value="${n}"></label>
    <label>${esc(t("sort_by"))}<select id="sort">${labels.map(([lab, col]) => `<option value="${esc(col)}"${col === sort ? " selected" : ""}>${esc(lab)}</option>`).join("")}</select></label></div>
    <div id="cards"></div>`;
  const go = () => { location.hash = `#${route}?sort=${encodeURIComponent(host.querySelector("#sort").value)}&n=${host.querySelector("#n").value}`; };
  host.querySelector("#sort").addEventListener("change", go);
  host.querySelector("#n").addEventListener("input", e => { host.querySelector("#nval").textContent = e.target.value; });
  host.querySelector("#n").addEventListener("change", go);
  const cards = rows => rows.slice(0, n).map(([i, v], k) => leaderCard(k + 1, list[i], v)).join("");
  host.querySelector("#cards").innerHTML = cards(R.lists[sort]);
  if (kind === "p") {
    host.appendChild(el("<hr>" + det(esc(t("reliever_rank_title")), cap(h("reliever_rank_caption")) + cards(R.rel[sort]))));
  }
}

function standingsPage(host, q) {
  const S = D.standings;
  host.innerHTML = `<h3>${esc(t("standings_title"))}</h3>` + info(h("standings_info")) + cap(h("stan_standings_note")) +
    `<h2>${esc(t("standings_2026_title"))}</h2>` + cap(h("standings_2026_caption"));
  for (const [lgc, lab] of [["CL", t("central_league")], ["PL", t("pacific_league")]]) {
    const lg = S.lg[lgc];
    let s = `<p><strong>${esc(lab)}</strong></p>`;
    lg.forEach((r, i) => {
      const g = glow(r.team), rank = i + 1, medal = RANK_MEDAL[rank] || "";
      const badgeM = r.mc > 0 ? `<span style="color:#ff9944;font-size:11px;background:#2a1500;padding:2px 6px;border-radius:4px;white-space:nowrap;">${esc(fmt(t("missing_badge"), { n: r.mc }))}</span>` : "";
      s += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;padding:10px 14px;margin:4px 0;background:#0d0d24;border-left:4px solid ${g};border-radius:6px;">
        <span style="min-width:24px;font-size:16px;text-align:center;">${medal || rank}</span>
        <span style="min-width:70px;color:${g};font-weight:bold;font-size:15px;">${esc(teamDisp(r.team))}</span>
        <span style="color:#00e5ff;font-size:18px;font-weight:bold;">${esc(r.W)}${esc(t("wins_suffix"))}</span>
        <span style="color:#888;font-size:13px;white-space:nowrap;">${esc(r.L)}${esc(t("losses_suffix"))}</span>
        <span style="color:#aaa;font-size:11px;white-space:nowrap;">${esc(t("wpct_prefix"))}${esc(r.wpct)}</span>
        <span style="color:#666;font-size:11px;white-space:nowrap;">${esc(t("rs_label"))}${esc(r.rs)} / ${esc(t("ra_label"))}${esc(r.ra)}</span>${badgeM}</div>`;
    });
    host.appendChild(el(s));
    const rev = lg.slice().reverse();
    plot(chartDiv(host), [{ type: "bar", name: t("pred_wins_label"), orientation: "h", y: rev.map(r => teamDisp(r.team)),
      x: rev.map(r => r.w), marker: { color: rev.map(r => D.teams.color[r.team] || "#333") } }], {
      height: 300, xaxis: { title: { text: t("pred_wins_label") }, range: [0, Math.max(...lg.map(r => r.w)) * 1.1], gridcolor: "#222" },
      yaxis: { gridcolor: "#222" }, margin: { l: 90, r: 10, t: 10, b: 50 },
    });
  }
  let s = `<hr><p><strong>${esc(t("team_sim_title"))}</strong></p>` + cap(h("team_sim_note"));
  for (const [lgc, lab] of [["CL", t("central_league")], ["PL", t("pacific_league")]]) {
    s += `<p><strong>${esc(lab)}</strong></p>` + table(S.sim[lgc][LANG]);
  }
  const sep = LANG === "en" ? " / " : "、";
  let miss = h("missing_expander_content") + "<hr>";
  for (const [lgc, lab] of [["CL", t("central_league")], ["PL", t("pacific_league")]]) {
    miss += `<p><strong>${esc(lab)}</strong></p><ul class="plain">`;
    for (const tm of (lgc === "CL" ? D.teams.central : D.teams.pacific)) {
      const m = D.top.team[tm].missing;
      if (!m.length) { miss += `<li><strong>${esc(teamDisp(tm))}</strong>: ${esc(t("all_projected"))}</li>`; continue; }
      const parts = m.map(x => `${esc(x.name)}（${esc(t(x.kind === "foreign" ? "foreign_player" : "rookie_no_data"))}, ${esc(t("wraa_zero_inline"))}）`);
      miss += `<li><strong>${esc(teamDisp(tm))}</strong>: ${esc(fmt(t("n_players"), { n: m.length }))} — ${parts.join(sep)}</li>`;
    }
    miss += "</ul>";
  }
  s += det(esc(t("missing_expander_all")), miss) + det(esc(t("method_expander")), h("method_content"));
  host.appendChild(el(s));

  // past seasons
  const H = D.hist;
  const year = H.years.includes(parseInt(q.year, 10)) ? parseInt(q.year, 10) : H.years[H.years.length - 1];
  const hs = el(`<hr><h3>${esc(t("historical_title"))}</h3><div class="row"><label>${esc(t("year_label"))}<select id="hy">` +
    H.years.map(y => `<option${y === year ? " selected" : ""}>${y}</option>`).join("") + `</select></label></div>`);
  host.appendChild(hs);
  hs.querySelector("#hy").addEventListener("change", e => { location.hash = `#standings?year=${e.target.value}`; });
  const Y = H.by_year[String(year)];
  for (const [lgc, lab] of [["CL", t("central_league")], ["PL", t("pacific_league")]]) {
    const lg = Y[lgc];
    if (!lg.length) continue;
    let c = `<p><strong>${esc(lab)}</strong></p>`;
    lg.forEach((r, i) => {
      const g = glow(r.team), rank = i + 1, medal = RANK_MEDAL[rank] || "";
      const dc = r.pos ? "#4CAF50" : "#ff4466";
      const pred = r.kind === "marcel"
        ? `<span style="color:#00e5ff;font-size:12px;white-space:nowrap;">${esc(t("expected_prefix"))} ${esc(r.pv)}${esc(t("wins_suffix"))}</span>`
        : `<span style="color:#888;font-size:12px;white-space:nowrap;">${esc(t("pyth_prefix"))} ${esc(r.pv)}${esc(t("wins_suffix"))}</span>`;
      c += `<div style="display:flex;flex-wrap:wrap;align-items:center;gap:4px 8px;padding:8px 12px;margin:4px 0;background:#0d0d24;border-left:3px solid ${g};border-radius:6px;">
        <span style="min-width:25px;font-size:14px;text-align:center;">${medal || rank}</span>
        <span style="min-width:90px;color:${g};font-weight:bold;white-space:nowrap;">${esc(teamDisp(r.team))}</span>
        <span style="color:#e0e0e0;white-space:nowrap;">${esc(fmt(t("record_fmt"), { w: r.W, l: r.L }))}</span>
        <span style="color:#888;font-size:12px;white-space:nowrap;">${esc(r.wpct)}</span>
        ${pred}<span style="color:${dc};font-size:12px;font-weight:bold;">${esc(r.diff)}</span></div>`;
    });
    host.appendChild(el(c));
    const rev = lg.slice().reverse(), names = rev.map(r => teamDisp(r.team));
    plot(chartDiv(host), [
      { type: "bar", name: t("actual_wins_bar"), orientation: "h", y: names, x: rev.map(r => r.W), marker: { color: rev.map(r => D.teams.color[r.team] || "#333") } },
      { type: "bar", name: t(Y.has_marcel ? "expected_wins_bar" : "pyth_wins_bar"), orientation: "h", y: names, x: rev.map(r => r.bar_pred), marker: { color: "#336699" } },
    ], {
      barmode: "group", height: 350, xaxis: { title: { text: t("wins_y") }, gridcolor: "#222" }, yaxis: { gridcolor: "#222" },
      margin: { l: 90, r: 10, t: 40, b: 50 }, legend: { orientation: "h", y: 1.12, font: { color: "#e0e0e0" } },
    });
  }
}

function simPage(host) {
  host.innerHTML = `<h3>${esc(t("team_sim_title"))}</h3>` + cap(h("team_sim_subtitle")) + info(h("team_sim_note"));
  for (const [lgc, lab] of [["CL", t("central_league")], ["PL", t("pacific_league")]]) {
    const S = D.sim[lgc];
    host.appendChild(el(`<h2>${esc(lab)}</h2><p><strong>${esc(t("prob_table_title"))}</strong></p>` + table(S[LANG]) +
      `<p><strong>${esc(fmt(t("fan_chart_title"), { league: lab }))}</strong></p>` + cap(h("fan_chart_note"))));
    const traces = [];
    for (const r of S.fan) {
      const color = D.teams.color[r.team] || "#333333", disp = teamDisp(r.team);
      traces.push({ type: "bar", y: [disp], x: [r.hi95 - r.lo95], base: [r.lo95], orientation: "h", showlegend: false,
        marker: { color: rgba(color, 0.2) }, hovertemplate: `95% CI: ${r.ci95}<extra>${disp}</extra>` });
      traces.push({ type: "bar", y: [disp], x: [r.hi80 - r.lo80], base: [r.lo80], orientation: "h", showlegend: false,
        marker: { color: rgba(color, 0.5) }, hovertemplate: `80% CI: ${r.ci80}<extra>${disp}</extra>` });
      traces.push({ type: "scatter", x: [r.med], y: [disp], mode: "markers+text", marker: { size: 12, color: color, symbol: "diamond" },
        text: [r.med_txt], textposition: "middle right", textfont: { color: "#e0e0e0", size: 12 }, showlegend: false,
        hovertemplate: `Median: ${r.med_hover}W<extra>${disp}</extra>` });
    }
    plot(chartDiv(host), traces, {
      height: Math.max(350, S.fan.length * 70), barmode: "overlay",
      xaxis: { title: { text: t("pred_wins_label") }, gridcolor: "#333" },
      yaxis: { gridcolor: "#333", categoryorder: "array", categoryarray: S.fan.map(r => teamDisp(r.team)).reverse() },
      margin: { l: 100, r: 20, t: 10, b: 40 },
    });
  }
  host.appendChild(el(det(esc(t("mc_method_expander")), h("mc_method_content"))));
}

function wpctPage(host, q) {
  const [y0, y1] = D.wpct.years;
  const team = D.teams.order.includes(q.team) ? q.team : D.teams.order[0];
  const year = Math.max(y0, Math.min(y1, parseInt(q.year, 10) || y1));
  host.innerHTML = `<h3>${esc(t("team_wpct_title"))}</h3><div class="row">
    <label>${esc(t("team_label"))}<select id="tm">${D.teams.order.map(tm => `<option value="${esc(tm)}"${tm === team ? " selected" : ""}>${esc(teamDisp(tm))}</option>`).join("")}</select></label>
    <label>${esc(t("year_label"))}: <b id="yv">${year}</b><input type="range" id="yr" min="${y0}" max="${y1}" step="1" value="${year}"></label></div><div id="wcard"></div>`;
  const go = () => { location.hash = `#wpct?team=${encodeURIComponent(host.querySelector("#tm").value)}&year=${host.querySelector("#yr").value}`; };
  host.querySelector("#tm").addEventListener("change", go);
  host.querySelector("#yr").addEventListener("input", e => { host.querySelector("#yv").textContent = e.target.value; });
  host.querySelector("#yr").addEventListener("change", go);
  const out = host.querySelector("#wcard");
  const c = D.wpct.cards[`${team}|${year}`];
  if (!c) { out.innerHTML = warn(esc(fmt(t("no_data_team_year"), { team: teamDisp(team), year: year }))); return; }
  const g = glow(team);
  const cell = (lab, val, color, size) => `<div style="text-align:center;padding:8px;background:#1a1a2e;border-radius:8px;">
    <div style="color:#888;font-size:11px;">${esc(lab)}</div><div style="color:${color};font-size:${size}px;font-weight:bold;">${val}</div></div>`;
  out.innerHTML = `<div style="background:linear-gradient(135deg,#0d0d24,#1a1a3a);border:1px solid ${g}44;border-radius:12px;padding:16px;margin:8px 0;box-shadow:0 0 15px ${g}22;">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;">
      <span style="color:${g};font-size:20px;font-weight:bold;">${esc(teamDisp(team))}</span>
      <span style="color:#888;font-size:14px;">${esc(fmt(t("year_fmt"), { year: year }))}</span></div>
    <div style="display:grid;grid-template-columns:1fr 1fr;gap:10px;">` +
    cell(t("actual_wpct"), esc(c.actual), "#e0e0e0", 22) + cell(t("pred_wpct"), esc(c.pyth), "#00e5ff", 22) +
    cell(t("actual_record"), esc(fmt(t("record_fmt"), { w: c.W, l: c.L })), "#e0e0e0", 18) +
    cell(t("expected_wins"), `${esc(c.pw)} <span style="font-size:12px;color:${c.good ? "#4CAF50" : "#ff4466"};">(${esc(c.diff)} ${esc(t("vs_actual"))})</span>`, "#ffaa44", 18) +
    `</div></div>`;
  const x = `${t("rs_label")} / ${t("ra_label")}`;
  plot(chartDiv(out), [
    { type: "bar", name: t("rs_label"), x: [x], y: [c.RS], marker: { color: "#4CAF50" } },
    { type: "bar", name: t("ra_label"), x: [x], y: [c.RA], marker: { color: "#F44336" } },
  ], { barmode: "group", height: 300, xaxis: { gridcolor: "#333" }, yaxis: { gridcolor: "#333" }, margin: { l: 50, r: 10, t: 20, b: 40 } });
}

function foreignPage(host, q) {
  const F = D.foreign;
  const all = t("all_teams");
  const team = F.teams.includes(q.team) ? q.team : "";
  host.innerHTML = `<h3>${esc(t("foreign_title"))}</h3>` + cap(h("foreign_subtitle")) + info(h("foreign_note")) +
    `<div class="row"><label>${esc(t("team_label"))}<select id="ft"><option value="">${esc(all)}</option>` +
    F.teams.map(tm => `<option value="${esc(tm)}"${tm === team ? " selected" : ""}>${esc(teamDisp(tm))}</option>`).join("") + `</select></label></div>`;
  host.querySelector("#ft").addEventListener("change", e => { location.hash = `#foreign?team=${encodeURIComponent(e.target.value)}`; });
  const head = r => {
    const g = glow(r.team);
    return `<div style="background:linear-gradient(135deg,#0d0d24,#1a1a3a);border:1px solid ${g}44;border-radius:12px;padding:16px;margin:8px 0;box-shadow:0 0 15px ${g}22;">
      <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;">
        <div><span style="color:#e0e0e0;font-size:18px;font-weight:bold;">${esc(r.p)}</span><span style="color:#888;font-size:12px;margin-left:8px;">${esc(r.origin)}</span></div>
        <span style="color:${g};font-size:12px;border:1px solid ${g}66;padding:2px 8px;border-radius:4px;white-space:nowrap;">${esc(teamDisp(r.team))}</span></div></div>`;
  };
  const sec = (rows, titleKey, prevKey, valKey, label, inv) => {
    if (!rows.length) return;
    host.appendChild(el(`<h2>${esc(t(titleKey))}</h2>`));
    for (const r of rows.filter(r => !team || r.team === team)) {
      host.appendChild(el(head(r) + `<div class="metrics">${metric(t(prevKey), r.prev)}${metric(t(valKey), r.v)}</div>`));
      if (r.ci) ciBar(host, r.c, r.ci, label, glow(r.team), inv);
    }
  };
  sec(F.h, "foreign_hitters_title", "prev_woba_label", "bayes_ops_label", "OPS", false);
  sec(F.p, "foreign_pitchers_title", "prev_era_label", "bayes_era_label", "ERA", true);
  host.appendChild(el(det(esc(t("foreign_method_expander")), h("foreign_method_content"))));
}

// ---------- shell ----------
function parseHash() {
  const raw = location.hash.replace(/^#/, "");
  const [path, qs] = raw.split("?");
  const q = {};
  if (qs) for (const kv of qs.split("&")) { const [k, v] = kv.split("="); if (k) q[decodeURIComponent(k)] = decodeURIComponent(v || ""); }
  const page = PAGES.find(p => ROUTE[p] === path) || "page_top";
  return { page, q };
}
function render() {
  const { page, q } = parseHash();
  document.documentElement.lang = LANG;
  document.querySelectorAll(".lang button").forEach(b => b.classList.toggle("on", b.dataset.lang === LANG));
  document.getElementById("title").textContent = t("sidebar_title");
  document.getElementById("season").textContent = `${D.meta.target_year} Season`;
  document.getElementById("nav").innerHTML = PAGES.map(p => `<a href="#${ROUTE[p]}" class="${p === page ? "on" : ""}">${esc(t(p))}</a>`).join("");
  const glossary = det(esc(t("glossary")), `<ul class="plain">` +
    ["glossary_ops", "glossary_era", "glossary_whip", "glossary_woba", "glossary_wrcplus"].map(k => `<li>${h(k)}</li>`).join("") + "</ul>");
  document.getElementById("footer").innerHTML = (LANG === "en" ? `<p>${esc(t("player_name_note"))}</p>` : "") + glossary +
    `<p>${h("data_source")}　Code MIT — <a href="https://github.com/yasumorishima/npb-prediction">GitHub</a></p>`;
  const host = document.getElementById("app");
  host.innerHTML = "";
  const body = document.createElement("div");
  host.appendChild(el(cap(h("data_source"))));
  host.appendChild(body);
  const fn = { page_top: pageTop, page_standings: standingsPage, page_team_sim: simPage,
    page_hitter_rank: (b, qq) => rankPage(b, qq, "h"), page_pitcher_rank: (b, qq) => rankPage(b, qq, "p"),
    page_team_wpct: wpctPage, page_hitter: (b, qq) => searchPage(b, qq, "h"), page_pitcher: (b, qq) => searchPage(b, qq, "p"),
    page_foreign: foreignPage }[page];
  fn(body, q);
}
document.querySelectorAll(".lang button").forEach(b => b.addEventListener("click", () => {
  LANG = b.dataset.lang;
  try { localStorage.setItem("npb_lang", LANG); } catch (e) { /* no storage */ }
  if (D) render();
}));
window.addEventListener("hashchange", () => { if (D) { render(); window.scrollTo(0, 0); } });
fetch("data.json").then(r => { if (!r.ok) throw new Error(r.status); return r.json(); }).then(d => { D = d; render(); })
  .catch(e => { document.getElementById("app").innerHTML = `<div class="box err">Failed to load data (${esc(e.message)}).</div>`; });
