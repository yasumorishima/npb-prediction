// docs/images/ballparks.png, the homes of the 12 teams from behind the plate: NODE_PATH=$(npm root -g) node docs/ballparks_shot.js <url of a built site>
const { chromium } = require('playwright'), path = require('path');
(async () => {
  const b = await chromium.launch(), p = await b.newPage({ viewport: { width: 1440, height: 1090 }, colorScheme: 'light' }); await p.goto(process.argv[2] + '#how'); await p.waitForSelector('h1');
  await p.evaluate(async () => {
    const T = await import('./vendor/three.module.min.js'), { backdrop } = await import('./backdrop.js'), r = new T.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true }), s = new T.Scene(), cam = new T.PerspectiveCamera(62, 16 / 9, 1, 12000); r.setSize(960, 540); s.background = new T.Color('#4f97de'); s.fog = new T.Fog('#b9dcf4', 1400, 9000);
    s.add(new T.HemisphereLight('#e8efff', '#58634c', 2.6)); const u = new T.DirectionalLight('#fff3d8', 2.6); u.position.set(-90, 200, 170); s.add(u); const B = backdrop(s, 1, [0, 0], new T.Group()); B.light(true); cam.position.set(0, 30, 60); cam.lookAt(0, 28, -300);
    const out = document.createElement('div'); out.id = 'sheet'; out.style.cssText = 'position:fixed;inset:0;display:grid;grid-template-columns:repeat(3,1fr);gap:4px;background:#fff;z-index:9';
    for (const id of Object.values(HOMES)) { const f = await Parks.get(id, 9999, false); B.show(f); r.render(s, cam); const c = document.createElement('canvas'), e = document.createElement('div'), n = document.createElement('b'); c.width = 960; c.height = 540; c.getContext('2d').drawImage(r.domElement, 0, 0); c.style.cssText = 'width:100%;display:block'; e.style.position = 'relative'; n.textContent = f.ja; n.style.cssText = 'position:absolute;left:8px;top:8px;background:#0a101dd0;color:#fff;border-radius:8px;padding:3px 10px;font-size:15px'; e.append(c, n); out.append(e); }
    document.body.append(out);
  });
  await p.locator('#sheet').screenshot({ path: path.join(__dirname, 'images', 'ballparks.png') }); await b.close();
})();
