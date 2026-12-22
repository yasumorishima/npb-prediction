// README pictures of the site: node docs/app_gif.js <frame dir> [site URL], then
//   python docs/make_readme_figs.py --app-gif <frame dir>
// Four screenshots: the check of the season, one team, one player, a past season.
const { chromium } = require('playwright');
const dir = process.argv[2], base = (process.argv[3] || 'https://yasumorishima.github.io/npb-prediction/').replace(/#.*$/, '');
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1100, height: 860 }, deviceScaleFactor: 2 });
  const pages = ['#result', '#team/阪神', '#players/bat', '#past/2025'];
  for (let i = 0; i < pages.length; i++) {
    await p.goto(base + pages[i]); await p.reload(); await p.waitForSelector('h1');
    if (i === 2) await p.click('.row button >> nth=2');
    await p.screenshot({ path: `${dir}/app_${i}.png` });
  }
  await b.close();
})();
