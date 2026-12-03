// README GIF of the live Streamlit app (https://npb-prediction.streamlit.app/).
// Usage (Playwright installed): node docs/app_gif.js <frame dir>
//   then: python docs/make_readme_figs.py --app-gif <frame dir>
// Takes four screenshots: top page, team simulation (fan chart), batter forecast for
// the first quick button, foreign player forecast. Nothing is typed into the page.
const { chromium } = require('playwright');
const dir = process.argv[2];
(async () => {
  const b = await chromium.launch();
  const p = await b.newPage({ viewport: { width: 1280, height: 860 }, deviceScaleFactor: 1 });
  await p.goto('https://npb-prediction.streamlit.app/', { waitUntil: 'domcontentloaded', timeout: 90000 });
  await p.waitForTimeout(30000);
  const fr = p.frames().find(f => f.url().includes('/~/+/')) || p.mainFrame();
  await p.screenshot({ path: `${dir}/app_0.png` });
  const go = async (name) => { await fr.getByText(name, { exact: true }).first().click(); await p.waitForTimeout(9000); };
  await go('チームシミュレーション');
  await fr.getByText(/勝数分布（ファンチャート）/).first().evaluate(e => e.scrollIntoView({ block: 'start' })); await p.waitForTimeout(4000);
  await p.screenshot({ path: `${dir}/app_1.png` });
  await go('打者予測');
  await fr.getByRole('button').filter({ hasText: /^牧$/ }).first().click(); await p.waitForTimeout(8000);
  await p.screenshot({ path: `${dir}/app_2.png` });
  await go('外国人選手予測');
  await p.screenshot({ path: `${dir}/app_3.png` });
  const text = await fr.evaluate(() => document.body.innerText);
  if (/error|Traceback|gone to sleep/i.test(text)) { console.error('app shows an error/sleep screen'); process.exit(1); }
  await b.close();
})();
