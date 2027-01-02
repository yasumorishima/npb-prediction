// README pictures of the site: node docs/app_gif.js <frame dir> [site URL], then
//   python docs/make_readme_figs.py --app-gif <frame dir>
// The list of the 12 teams, the same in 3D frame by frame, then one team, one player, a past season.
const { chromium } = require('playwright');
const dir = process.argv[2], base = (process.argv[3] || 'https://yasumorishima.github.io/npb-prediction/').replace(/#.*$/, '');
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1000, height: 700 }, colorScheme: 'dark' });
  const pages = [['#result', 22], ['#team/阪神', 1], ['#players/bat', 0], ['#past/2023', 1]];
  for (let i = 0; i < pages.length; i++) {
    const [hash, n] = pages[i]; await p.goto(base + hash); await p.reload(); await p.waitForSelector('h1');
    if (!n) { await p.click('.row button >> nth=2'); await p.screenshot({ path: `${dir}/app_${i}a_00.png` }); continue; }
    await p.waitForFunction(() => window.show3d && show3d());
    if (n > 1) { await p.screenshot({ path: `${dir}/app_${i}a_00.png` }); await p.evaluate(() => { document.querySelector('canvas').scrollIntoView({ block: 'center' }); }); } // the list first, then the picture below it
    for (let k = 0; k < n; k++) { await p.evaluate(z => show3d().seek(z), n > 1 ? k / (n - 1) : 1); await p.screenshot({ path: `${dir}/app_${i}b_${String(k).padStart(2, '0')}.png` }); }
  }
  await b.close();
})();
