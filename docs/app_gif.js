// README GIF of the public site (GitHub Pages, https://yasumorishima.github.io/npb-prediction/).
// Usage (Playwright installed): node docs/app_gif.js <frame dir> [site URL]
//   then: python docs/make_readme_figs.py --app-gif <frame dir>
// Takes four screenshots: top page, team simulation (fan chart), batter forecast for
// the first quick button, foreign player forecast. Nothing is typed into the page.
// (Until 2026-12-04 it filmed the Streamlit app, which is no longer deployed.)
const { chromium } = require('playwright');
const dir = process.argv[2];
const base = (process.argv[3] || 'https://yasumorishima.github.io/npb-prediction/').replace(/#.*$/, '');
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 1 });
  const errors = [];
  p.on('pageerror', e => errors.push(e.message));
  p.on('console', m => { if (m.type() === 'error') errors.push(m.text()); });
  const show = async (hash) => { await p.goto(base + hash, { waitUntil: 'networkidle', timeout: 90000 }); await p.waitForTimeout(1500); };
  await show('#top');
  await p.screenshot({ path: `${dir}/app_0.png` });
  await show('#sim');
  await p.getByText(/勝数分布（ファンチャート）/).first().evaluate(e => { e.scrollIntoView({ block: 'start' }); window.scrollBy(0, -110); });
  await p.waitForTimeout(800);
  await p.screenshot({ path: `${dir}/app_1.png` });
  await show('#hitter');
  await p.locator('.quick a').first().click(); await p.waitForTimeout(1500);
  await p.screenshot({ path: `${dir}/app_2.png` });
  await show('#foreign');
  await p.screenshot({ path: `${dir}/app_3.png` });
  if (errors.length) { console.error('page errors:', errors); process.exit(1); }
  await b.close();
})();
