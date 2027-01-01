// Addresses nobody should type, and what a failed download leaves on the page. NODE_PATH=$(npm root -g) node tests/site_odd_check.js [url]
const { chromium } = require('playwright'); const U = process.argv[2] || 'https://yasumorishima.github.io/npb-prediction/';
let n = 0, bad = 0; const ok = (c, m) => { n++; if (!c) { bad++; console.log('NG', m); } };
(async () => {
  const b = await chromium.launch(), page = async () => { const p = await (await b.newContext({ viewport: { width: 1280, height: 800 }, locale: 'ja-JP' })).newPage(); p.errs = []; p.on('pageerror', e => p.errs.push(e.message)); return p; };
  const text = p => p.evaluate(s => document.querySelector(s).innerText.trim(), '#app'), odd = async h => { const p = await page(); await p.goto(U + h); await p.waitForTimeout(1500); const t = await text(p); ok(!p.errs.length && t.length > 30 && !/undefined|NaN|\[object|native code|読み込/.test(t), `${h} ${p.errs} ${t.slice(0, 60)}`); await p.context().close(); };
  for (const h of ['#constructor', '#toString/x', '#__proto__', '#result/constructor', '#players/constructor', '#players/bat?team=constructor&sort=constructor', '#team/constructor', '#past/constructor']) await odd(h);
  await b.close(); console.log(bad ? `${bad} of ${n} NG` : `${n} ok`); process.exit(bad ? 1 : 0);
})();
