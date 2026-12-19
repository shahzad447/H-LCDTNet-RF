// Smart Disease Predictor - LC: research prototype application (runs fully on the device)
(() => {
  const $ = s => document.querySelector(s), $$ = s => document.querySelectorAll(s);
  const S = { seg: null, cls: null, rfCnn: null, rfForest: null, last: null, pendingFile: null,
    mode: (localStorage.getItem('sdplc_mode') || CONFIG.defaultMode) };
  if (!CONFIG.modes[S.mode]) S.mode = CONFIG.defaultMode;
  const store = {
    get(k) { try { return JSON.parse(localStorage.getItem(k) || '[]'); } catch (e) { return []; } },
    set(k, v) { try { localStorage.setItem(k, JSON.stringify(v)); return true; } catch (e) { toast('Could not save on this device'); return false; } },
  };
  function toast(t, ms = 2600) { const el = $('#toast'); el.textContent = t; el.hidden = false; clearTimeout(el._t); el._t = setTimeout(() => el.hidden = true, ms); }
  function go(id) { $$('.screen').forEach(s => s.classList.toggle('active', s.id === id)); window.scrollTo(0, 0); if (id === 'history') renderHistory(); }
  $$('[data-go]').forEach(b => b.addEventListener('click', () => go(b.dataset.go)));
  const validation = { get on() { return localStorage.getItem('sdplc_validation_mode') === '1'; }, set on(v) { localStorage.setItem('sdplc_validation_mode', v ? '1' : '0'); } };
  $('#validationToggle').checked = validation.on;
  $('#validationToggle').addEventListener('change', e => { validation.on = e.target.checked; toast(e.target.checked ? 'Validation mode on' : 'Validation mode off'); });

  // ---------- models ----------
  const OPT = { executionProviders: ['wasm'], graphOptimizationLevel: 'all' };
  async function loadModels() {
    const st = $('#modelStatus');
    try {
      ort.env.wasm.wasmPaths = new URL('lib/', location.href).href;
      ort.env.wasm.numThreads = (self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);
      st.textContent = 'Loading the models...'; st.className = 'status';
      if (!S.seg) S.seg = await ort.InferenceSession.create(CONFIG.models.seg, OPT);
      await ensureMode(S.mode);
      st.textContent = `Ready: ${CONFIG.modes[S.mode].model}. Everything runs on this device.`; st.className = 'status ok';
    } catch (e) { console.error(e); st.textContent = 'Could not load the models: ' + e.message; st.className = 'status err'; }
  }
  // only the model of the chosen mode is kept in memory (phones have little memory)
  async function ensureMode(mode) {
    if (mode === 'rf') {
      if (S.cls) { try { await S.cls.release(); } catch (e) {} S.cls = null; }
      if (!S.rfForest) S.rfForest = await (await fetch(CONFIG.models.rfForest)).json();
      if (!S.rfCnn) S.rfCnn = await ort.InferenceSession.create(CONFIG.models.rfCnn, OPT);
    } else {
      if (S.rfCnn) { try { await S.rfCnn.release(); } catch (e) {} S.rfCnn = null; }
      if (!S.cls) S.cls = await ort.InferenceSession.create(CONFIG.models.cls, OPT);
    }
  }
  const ready = () => S.seg && (S.mode === 'rf' ? (S.rfCnn && S.rfForest) : S.cls);
  function showMode() {
    $$('input[name="mode"]').forEach(r => r.checked = r.value === S.mode);
    $('#modelStep').textContent = 'Running the ' + CONFIG.modes[S.mode].model + ' model';
  }
  $$('input[name="mode"]').forEach(r => r.addEventListener('change', e => {
    if (!e.target.checked) return; S.mode = e.target.value; localStorage.setItem('sdplc_mode', S.mode); showMode(); loadModels();
  }));
  showMode();
  loadModels();

  function toTensor(rgb, n) {           // HWC 0..255 -> NCHW 0..1
    const t = new Float32Array(3 * n * n);
    for (let i = 0; i < n * n; i++) { t[i] = rgb[i * 3] / 255; t[n * n + i] = rgb[i * 3 + 1] / 255; t[2 * n * n + i] = rgb[i * 3 + 2] / 255; }
    return new ort.Tensor('float32', t, [1, 3, n, n]);
  }
  const roundAll = IM.roundAll;  // uint8 steps, as in training
  const step = (k, cls) => { const li = $(`#steps [data-step="${k}"]`); li.className = cls; };
  const tick = () => new Promise(r => setTimeout(r, 20));

  // ---------- pipeline ----------
  function runModel(x224) {               // H-LCDTNet: NHWC, 0..255; mean of the image and its mirror (test-time augmentation)
    const n = CONFIG.inputSize, a = new Float32Array(n * n * 3), b = new Float32Array(n * n * 3);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let k = 0; k < 3; k++) {
      a[(y * n + x) * 3 + k] = x224[(y * n + x) * 3 + k]; b[(y * n + x) * 3 + k] = x224[(y * n + n - 1 - x) * 3 + k]; }
    return Promise.all([a, b].map(t => S.cls.run({ image: new ort.Tensor('float32', t, [1, n, n, 3]) })))
      .then(([o1, o2]) => Array.from(o1.probs.data).map((v, i) => (v + o2.probs.data[i]) / 2));
  }
  // H-LCDTNet-RF: 156 colour/texture descriptors -> CNN branch (image and its mirror) and forest branch -> adaptive fusion
  async function runRF(x224) {
    const n = CONFIG.inputSize, u8 = Uint8Array.from(x224, v => Math.max(0, Math.min(255, Math.round(v))));
    const hf = HC.features(u8, n, n), a = new Float32Array(n * n * 3), b = new Float32Array(n * n * 3);
    for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) for (let k = 0; k < 3; k++) {
      a[(y * n + x) * 3 + k] = u8[(y * n + x) * 3 + k]; b[(y * n + x) * 3 + k] = u8[(y * n + n - 1 - x) * 3 + k]; }
    const [iImg, iHc] = S.rfCnn.inputNames, out = S.rfCnn.outputNames[0];
    const outs = [];
    for (const t of [a, b]) outs.push(await S.rfCnn.run({ [iImg]: new ort.Tensor('float32', t, [1, n, n, 3]), [iHc]: new ort.Tensor('float32', hf, [1, hf.length]) }));
    const pCnn = (outs[0][out].data[1] + outs[1][out].data[1]) / 2, pRf = HC.forestProb(S.rfForest, hf);
    const f = HC.fuse(pCnn, pRf, S.rfForest);
    return { pCnn, pRf, pc: f.pc, pr: f.pr, wCnn: f.w, p: f.p, threshold: S.rfForest.threshold };
  }
  function decide(p) {
    if (p[0] >= CONFIG.healthyCut) return 'healthy';
    const q = p[2] / Math.max(p[1] + p[2], 1e-6);
    if (Math.max(q, 1 - q) < CONFIG.tau) return 'not_confirmed';
    return q >= 0.5 ? 'lung_cancer' : 'lung_patient';
  }
  async function analyse(file, force = false) {
    if (!ready()) { toast('Models are still loading, please wait'); return; }
    go('analysis'); $('#qualityMsg').hidden = true; $('#retryBox').hidden = true; $('#qualityMsg').innerHTML = '';
    ['load', 'quality', 'seg', 'harm', 'model'].forEach(k => step(k, '')); S.pendingFile = file;
    try {
      step('load', 'doing'); await tick();
      const img = await IM.fileToRGB(file, 1024); const { w, h } = img;
      IM.draw($('#cvPhoto'), img.data, w, h); step('load', 'done');
      const problems = [];

      step('seg', 'doing'); await tick();
      let { mask, kind } = IM.maskOf(img), frac = 0;
      if (mask) { let a = 0; for (let i = 0; i < w * h; i++) a += mask[i]; if (a < 0.02 * w * h) mask = null; }
      if (!mask) {
        kind = 'photo';
        const sq = IM.padSquare(img.data, w, h, 3, CONFIG.segSize);
        const so = await S.seg.run({ image: toTensor(roundAll(sq.data), CONFIG.segSize) });
        const logits = so[S.seg.outputNames[0]].data, N = CONFIG.segSize;
        let m256 = new Uint8Array(N * N); for (let i = 0; i < N * N; i++) m256[i] = logits[i] > 0 ? 1 : 0;
        m256 = IM.polish(m256, N, N);
        const s = sq.s, big = IM.resize(Float32Array.from(m256), N, N, s, s, 1); mask = new Uint8Array(w * h);
        for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) mask[y * w + x] = big[(y + sq.oy) * s + x + sq.ox] >= 0.5 ? 1 : 0;
      }
      let area = 0; for (let i = 0; i < w * h; i++) area += mask[i]; frac = area / (w * h);
      const mv = new Float32Array(w * h * 3); for (let i = 0; i < w * h; i++) { const k = mask[i] ? 1 : 0.25; mv[i * 3] = img.data[i * 3] * k; mv[i * 3 + 1] = img.data[i * 3 + 1] * k; mv[i * 3 + 2] = img.data[i * 3 + 2] * k; }
      IM.draw($('#cvMask'), mv, w, h);
      if (!area) { step('seg', 'fail'); throw new Error('no tongue'); }
      if (kind === 'photo') {
        if (frac < CONFIG.quality.minTongueFrac) problems.push('No tongue was found. Stick the tongue out fully and fill more of the photo with the mouth.');
        else if (frac > CONFIG.quality.maxTongueFrac) problems.push('The tongue area looks wrong. Hold the phone a bit further away.');
      }
      // ordinary photo: is the whole tongue inside it? (tongue pixels on the photo edge mean it is cut off;
      // tongues that are already cut out are tightly cropped, so they are not checked)
      if (kind === 'photo') {
        let edge = 0; for (let x = 0; x < w; x++) edge += mask[x] + mask[(h - 1) * w + x]; for (let y = 1; y < h - 1; y++) edge += mask[y * w] + mask[y * w + w - 1];
        if (edge / (2 * (w + h)) > CONFIG.quality.maxEdgeFrac) problems.push(CONFIG.messages.notWhole);
      }
      step('seg', 'done');

      step('quality', 'doing'); await tick();
      let mean = null;
      if (kind === 'photo') {       // brightness of the whole photo (not useful for a tongue that is already cut out)
        mean = 0; for (let i = 0; i < w * h; i++) mean += 0.299 * img.data[i * 3] + 0.587 * img.data[i * 3 + 1] + 0.114 * img.data[i * 3 + 2]; mean /= w * h;
        if (mean < CONFIG.quality.minMean) problems.push('The photo is too dark. Use more light.');
        if (mean > CONFIG.quality.maxMean) problems.push('The photo is too bright or has strong glare.');
      }
      // sharpness of the tongue at 288 px (same check as Smart Disease Predictor v1.0)
      let x0 = w, x1 = -1, y0 = h, y1 = -1;
      for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
      const bw = x1 - x0 + 1, bh = y1 - y0 + 1, crop = new Float32Array(bw * bh * 3);
      for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) { const si = (y + y0) * w + x + x0, di = y * bw + x, k = mask[si];
        crop[di * 3] = img.data[si * 3] * k; crop[di * 3 + 1] = img.data[si * 3 + 1] * k; crop[di * 3 + 2] = img.data[si * 3 + 2] * k; }
      const c288 = roundAll(IM.padSquare(crop, bw, bh, 3, 288).data), g = new Float32Array(288 * 288);
      for (let i = 0; i < g.length; i++) g[i] = 0.299 * c288[i * 3] + 0.587 * c288[i * 3 + 1] + 0.114 * c288[i * 3 + 2];
      const sharp = IM.laplacianVar(g, 288, 288);
      if (sharp < CONFIG.quality.minSharp) problems.push('The photo looks blurred. Hold the phone still and tap to focus.');
      step('quality', problems.length ? 'fail' : 'done');
      if (problems.length && !force) {
        $('#qualityMsg').innerHTML = '<b>' + CONFIG.messages.notRead + '</b><br>' + problems.map(p => '• ' + p).join('<br>'); $('#qualityMsg').hidden = false; $('#retryBox').hidden = false; return;
      }

      step('harm', 'doing'); await tick();
      const h256 = await IM.harmonise(img, mask, CONFIG);
      if (!h256) { step('harm', 'fail'); throw new Error('no tongue'); }
      const x224 = IM.resizePIL(h256, CONFIG.harmonSize, CONFIG.harmonSize, CONFIG.inputSize, CONFIG.inputSize, 3);
      IM.draw($('#cvCrop'), x224, CONFIG.inputSize, CONFIG.inputSize); step('harm', 'done');

      step('model', 'doing'); await tick();
      const res = { time: new Date().toISOString(), mode: S.mode, model: CONFIG.modes[S.mode].model, input: kind,
                    quality: { mean: mean == null ? null : +mean.toFixed(1), sharp: +sharp.toFixed(1), tongueFrac: +frac.toFixed(4), warnings: problems } };
      if (S.mode === 'rf') { res.rf = await runRF(x224); res.decision = res.rf.p >= res.rf.threshold ? 'rf_cancer' : 'rf_healthy'; }
      else { res.probs = await runModel(x224); res.decision = decide(res.probs); }
      step('model', 'done');
      const th = document.createElement('canvas'); th.width = th.height = 96; th.getContext('2d').drawImage($('#cvCrop'), 0, 0, 96, 96);
      res.thumb = th.toDataURL('image/jpeg', 0.7);
      showResult(res, x224);
    } catch (e) {
      console.error(e);
      if (e.message !== 'no tongue') toast('Error: ' + e.message);
      $('#qualityMsg').innerHTML = $('#qualityMsg').innerHTML || '• No tongue was found. Please take another photo.'; $('#qualityMsg').hidden = false;
      $('#retryBox').hidden = false; $('#forceBtn').hidden = true; return;
    }
  }
  $('#forceBtn').addEventListener('click', () => S.pendingFile && analyse(S.pendingFile, true));
  ['#camInput', '#fileInput'].forEach(id => $(id).addEventListener('change', e => { const f = e.target.files[0]; e.target.value = ''; if (f) { $('#forceBtn').hidden = false; analyse(f); } }));

  // ---------- result ----------
  const pct = v => (v * 100).toFixed(0) + '%';
  function pbar(label, p, col) {
    return `<div class="bar-row"><div class="lbl" style="font-weight:500;font-size:13px">${label}</div><div class="bar"><div class="fill" style="width:${(p * 100).toFixed(1)}%;background:${col}"></div></div><div class="level" style="background:#EDF1F0">${pct(p)}</div></div>`;
  }
  const KIND = { alpha: 'a tongue already cut out (transparent background)', white: 'a tongue already cut out (white background)', black: 'a tongue already cut out (black background)', photo: 'an ordinary photo (tongue found by TongueSeg-MNv3)' };
  function showResult(r, x224) {
    const v = CONFIG.verdicts[r.decision]; r.verdict = { level: v.cls, label: v.label, text: v.text }; S.last = r;
    $('#verdictCard').className = 'card verdict ' + v.cls; $('#verdictLabel').textContent = v.label;
    $('#verdictText').textContent = v.text + (r.quality.warnings.length ? ' ' + CONFIG.messages.lowQuality : '');
    if (r.mode === 'rf') {
      const f = r.rf;
      $('#classBars').innerHTML = pbar('Lung cancer group', f.p, 'var(--high)') + pbar('Healthy', 1 - f.p, 'var(--low)');
      $('#scoreNote').textContent = 'H-LCDTNet-RF joins two branches: a CNN branch that looks at the whole tongue image and a customised random forest that looks at 60 colour and texture descriptors. The branch that is more confident gets more weight. The decision line is 50 %. The percentages are model scores, not a measured amount of disease.';
      $('#stageBars').innerHTML = '<h3>Branch scores (lung cancer group, centred on each branch threshold)</h3>' +
        pbar('CNN branch', f.pc, 'var(--brand)') + pbar('Forest branch', f.pr, 'var(--brand)') +
        '<h3>Weight given to each branch for this photo</h3>' + pbar('CNN branch', f.wCnn, 'var(--brand)') + pbar('Forest branch', 1 - f.wCnn, 'var(--brand)');
    } else {
      const cols = ['var(--low)', 'var(--mod)', 'var(--high)'];
      $('#classBars').innerHTML = CONFIG.classes.map((c, i) => pbar(c, r.probs[i], cols[i])).join('');
      $('#scoreNote').textContent = 'H-LCDTNet decides in two steps: first healthy or not healthy, then which lung pattern. A lung pattern is named only when the model is clearly sure; otherwise the result is "lung issue not confirmed". The percentages are model scores, not a measured amount of disease.';
      const un = r.probs[1] + r.probs[2], q = r.probs[2] / Math.max(un, 1e-6);
      $('#stageBars').innerHTML = '<h3>Step 1: healthy or not</h3>' + pbar('Not healthy', un, 'var(--brand)') +
        '<h3>Step 2: which lung pattern (share of the not-healthy score)</h3>' + pbar('Lung cancer group', q, 'var(--brand)') + pbar('Lung patient group', 1 - q, 'var(--brand)');
    }
    $('#kindNote').textContent = 'Model: ' + r.model + '. Input: ' + KIND[r.input] + '.';
    IM.draw($('#cvCrop2'), x224, CONFIG.inputSize, CONFIG.inputSize);
    const hist = store.get('sdplc_history'); hist.unshift(r); store.set('sdplc_history', hist.slice(0, 200));
    $('#validationCard').hidden = !validation.on; $('#vSaved').textContent = '';
    go('result');
  }
  $('#saveValidation').addEventListener('click', () => {
    if (!S.last) return; const dx = $('#vDx').value; if (!dx) { toast('Please choose the doctor\'s diagnosis'); return; }
    const rec = { time: S.last.time, code: $('#vCode').value.trim(), age: $('#vAge').value, gender: $('#vGender').value, doctor_dx: dx, notes: $('#vNotes').value.trim(),
                  decision: S.last.decision, verdict: S.last.verdict.label, ...scoreCols(S.last),
                  input: S.last.input, q_mean: S.last.quality.mean, q_sharp: S.last.quality.sharp, q_tongue_frac: S.last.quality.tongueFrac,
                  model: S.last.model, app_version: 'LC ' + CONFIG.version };
    const v = store.get('sdplc_validation'); v.push(rec); if (store.set('sdplc_validation', v)) { $('#vSaved').textContent = `Saved (${v.length} records on this device).`; ['#vCode', '#vAge', '#vNotes'].forEach(i => $(i).value = ''); $('#vDx').value = ''; $('#vGender').value = ''; }
  });

  // ---------- history and export ----------
  function scoreCols(r) {
    if (r.mode === 'rf') return { p_lung_cancer: r.rf.p, p_cnn_branch: r.rf.pCnn, p_forest_branch: r.rf.pRf, w_cnn: r.rf.wCnn };
    return { p_healthy: r.probs[0], p_lung_patient: r.probs[1], p_lung_cancer: r.probs[2] };
  }
  const scoreLine = r => r.mode === 'rf' ? `H-LCDTNet-RF · lung cancer group score ${(r.rf.p * 100).toFixed(0)}%`
    : `H-LCDTNet · Healthy ${(r.probs[0] * 100).toFixed(0)}% · Lung patient ${(r.probs[1] * 100).toFixed(0)}% · Lung cancer ${(r.probs[2] * 100).toFixed(0)}%`;
  function renderHistory() {
    const h = store.get('sdplc_history');
    $('#historyList').innerHTML = h.length ? h.map(r => `<div class="hist-item"><img src="${r.thumb || ''}" alt=""><div><div><b>${r.verdict ? r.verdict.label : ''}</b></div>
      <div class="fine">${scoreLine(r.mode ? r : Object.assign({ mode: 'three' }, r))}</div><div class="when">${new Date(r.time).toLocaleString()}</div></div></div>`).join('')
      : '<p class="fine">No results yet.</p>';
    const v = store.get('sdplc_validation'); if (!v.length) { $('#validationSummary').textContent = ''; return; }
    const map = { 'Healthy': 'healthy', 'Lung patient (not cancer)': 'lung_patient', 'Lung cancer': 'lung_cancer' };
    const lines = [`Validation records: ${v.length}.`];
    const v3 = v.filter(r => !r.model || r.model === 'H-LCDTNet'), known = v3.filter(r => map[r.doctor_dx]);
    if (known.length) {
      const agree = known.filter(r => r.decision === map[r.doctor_dx]).length;
      lines.push(`H-LCDTNet (3 classes): same as the doctor ${agree}/${known.length}.`);
    }
    const vr = v.filter(r => r.model === 'H-LCDTNet-RF'), kr = vr.filter(r => r.doctor_dx === 'Healthy' || r.doctor_dx === 'Lung cancer');
    if (kr.length) {
      const ca = kr.filter(r => r.doctor_dx === 'Lung cancer'), he = kr.filter(r => r.doctor_dx === 'Healthy');
      lines.push(`H-LCDTNet-RF: lung cancer flagged ${ca.filter(r => r.decision === 'rf_cancer').length}/${ca.length}, healthy called healthy ${he.filter(r => r.decision === 'rf_healthy').length}/${he.length}.`);
    }
    $('#validationSummary').innerHTML = lines.join(' ');
  }
  function toCSV(rows) {
    if (!rows.length) return ''; const keys = [...new Set(rows.flatMap(r => Object.keys(r)))];
    const esc = v => { v = v == null ? '' : typeof v === 'object' ? JSON.stringify(v) : String(v); return /[",\n]/.test(v) ? '"' + v.replace(/"/g, '""') + '"' : v; };
    return [keys.join(','), ...rows.map(r => keys.map(k => esc(r[k])).join(','))].join('\n');
  }
  async function saveFile(name, text) {
    const cap = window.Capacitor && window.Capacitor.Plugins;
    if (cap && cap.Filesystem) {
      try {
        const r = await cap.Filesystem.writeFile({ path: name, data: text, directory: 'DOCUMENTS', encoding: 'utf8' });
        if (cap.Share) await cap.Share.share({ title: name, url: r.uri, dialogTitle: 'Share or save the CSV' }).catch(() => {});
        toast('Saved to Documents/' + name); return;
      } catch (e) { console.error(e); }
    }
    const a = document.createElement('a'); a.href = URL.createObjectURL(new Blob([text], { type: 'text/csv' })); a.download = name; document.body.appendChild(a); a.click(); a.remove();
    toast('CSV saved: ' + name);
  }
  const stamp = () => new Date().toISOString().slice(0, 16).replace(/[:T]/g, '-');
  $('#exportHistory').addEventListener('click', () => {
    const h = store.get('sdplc_history').map(r => { r = r.mode ? r : Object.assign({ mode: 'three', model: 'H-LCDTNet' }, r);
      return { time: r.time, model: r.model, decision: r.decision, verdict: r.verdict && r.verdict.label, ...scoreCols(r), input: r.input, app_version: 'LC ' + CONFIG.version }; });
    if (!h.length) return toast('No results yet'); saveFile(`sdplc_results_${stamp()}.csv`, toCSV(h));
  });
  $('#exportValidation').addEventListener('click', () => { const v = store.get('sdplc_validation'); if (!v.length) return toast('No validation records yet'); saveFile(`sdplc_validation_${stamp()}.csv`, toCSV(v)); });
  $('#clearHistory').addEventListener('click', () => { if (confirm('Delete the result history on this device? Validation records are kept.')) { store.set('sdplc_history', []); renderHistory(); } });

  // test hook (used by the automated check only)
  window.__SDP = { analyse, decide, runModel, runRF, ensureMode, state: S };
})();
