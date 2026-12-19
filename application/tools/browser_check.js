const puppeteer = require('puppeteer-core');
(async () => {
  const b = await puppeteer.launch({ executablePath: '/usr/bin/google-chrome', args: ['--no-sandbox', '--disable-gpu'], headless: 'new' });
  const p = await b.newPage(); p.on('console', m => { if (m.type() === 'error') console.log('PAGE ERR', m.text()); });
  await p.goto('http://127.0.0.1:8765/index.html');
  await p.waitForFunction(() => document.querySelector('#modelStatus').className.includes('ok') || document.querySelector('#modelStatus').className.includes('err'), { timeout: 180000 });
  console.log(await p.$eval('#modelStatus', e => e.textContent));
  const list = await (await fetch('http://127.0.0.1:8765/testimgs/list.json')).json();  // serve web/ with test images in web/testimgs/ const out = [];
  for (const it of list) {
    const r = await p.evaluate(async f => {
      const blob = await (await fetch('testimgs/' + f)).blob(); const file = new File([blob], f, { type: blob.type });
      window.__SDP.state.last = null; await window.__SDP.analyse(file, true); const l = window.__SDP.state.last;
      return l ? { probs: l.probs, decision: l.decision, input: l.input, q: l.quality } : { err: document.querySelector('#qualityMsg').innerText };
    }, it.file);
    out.push({ ...it, ...r }); process.stdout.write('.');
  }
  require('fs').writeFileSync('js_out.json', JSON.stringify(out, null, 1));
  await p.screenshot({ path: 'result.png', fullPage: true });
  await b.close(); console.log('\ndone');
})();
