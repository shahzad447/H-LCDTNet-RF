// Image helpers that copy the Python preprocessing (OpenCV INTER_AREA / INTER_LINEAR / INTER_CUBIC, morphology,
// Pillow BILINEAR) closely, so the machine sees the same images as the H-LCDTNet training data (dataset v2).
// Images are Float32Array, interleaved, values 0..255, with c channels.
const IM = (() => {
  function resizeLinear(src, sw, sh, dw, dh, c) {
    const out = new Float32Array(dw * dh * c), fx = sw / dw, fy = sh / dh;
    for (let y = 0; y < dh; y++) {
      let sy = (y + 0.5) * fy - 0.5; if (sy < 0) sy = 0;
      let y0 = Math.floor(sy); if (y0 > sh - 1) y0 = sh - 1; const y1 = Math.min(y0 + 1, sh - 1), wy = sy - y0;
      for (let x = 0; x < dw; x++) {
        let sx = (x + 0.5) * fx - 0.5; if (sx < 0) sx = 0;
        let x0 = Math.floor(sx); if (x0 > sw - 1) x0 = sw - 1; const x1 = Math.min(x0 + 1, sw - 1), wx = sx - x0;
        for (let k = 0; k < c; k++) {
          const a = src[(y0 * sw + x0) * c + k], b = src[(y0 * sw + x1) * c + k], d = src[(y1 * sw + x0) * c + k], e = src[(y1 * sw + x1) * c + k];
          out[(y * dw + x) * c + k] = (a * (1 - wx) + b * wx) * (1 - wy) + (d * (1 - wx) + e * wx) * wy;
        }
      }
    }
    return out;
  }
  // exact area averaging along one axis (used when shrinking)
  function areaWeights(sn, dn) {
    const scale = sn / dn, w = [];
    for (let d = 0; d < dn; d++) {
      const a = d * scale, b = a + scale, list = [];
      for (let s = Math.floor(a); s < Math.min(Math.ceil(b), sn); s++) {
        const ov = Math.min(b, s + 1) - Math.max(a, s); if (ov > 1e-9) list.push([s, ov / scale]);
      }
      w.push(list);
    }
    return w;
  }
  function resizeArea(src, sw, sh, dw, dh, c) {
    const wx = areaWeights(sw, dw), wy = areaWeights(sh, dh), tmp = new Float32Array(dw * sh * c), out = new Float32Array(dw * dh * c);
    for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let v = 0; for (const [s, f] of wx[x]) v += src[(y * sw + s) * c + k] * f; tmp[(y * dw + x) * c + k] = v;
    }
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let v = 0; for (const [s, f] of wy[y]) v += tmp[(s * dw + x) * c + k] * f; out[(y * dw + x) * c + k] = v;
    }
    return out;
  }
  // like cv2.resize(..., INTER_AREA): area averaging when shrinking, bilinear when enlarging
  function resize(src, sw, sh, dw, dh, c) {
    if (sw === dw && sh === dh) return src.slice();
    if (dw <= sw && dh <= sh) return resizeArea(src, sw, sh, dw, dh, c);
    return resizeLinear(src, sw, sh, dw, dh, c);
  }
  function resizeNearest(src, sw, sh, dw, dh) {
    const out = new Uint8Array(dw * dh);
    for (let y = 0; y < dh; y++) { const sy = Math.min(sh - 1, Math.floor(y * sh / dh));
      for (let x = 0; x < dw; x++) out[y * dw + x] = src[sy * sw + Math.min(sw - 1, Math.floor(x * sw / dw))]; }
    return out;
  }
  // put an image in the middle of a black square (pad_square in Python) and resize
  function padSquare(src, w, h, c, out) {
    const s = Math.max(w, h), big = new Float32Array(s * s * c), oy = Math.floor((s - h) / 2), ox = Math.floor((s - w) / 2);
    for (let y = 0; y < h; y++) big.set(src.subarray(y * w * c, (y + 1) * w * c), ((y + oy) * s + ox) * c);
    return { data: resize(big, s, s, out, out, c), s, ox, oy };
  }
  // photo -> RGB (0..255) scaled to at most maxSide; alpha is kept when the file has transparent pixels (segmented PNG)
  async function fileToRGB(file, maxSide = 1024) {
    const bmp = await createImageBitmap(file, { imageOrientation: 'from-image', colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
    const W = bmp.width, H = bmp.height, cv = document.createElement('canvas'); cv.width = W; cv.height = H;
    const ctx = cv.getContext('2d', { willReadFrequently: true }); ctx.drawImage(bmp, 0, 0);
    const rgba = ctx.getImageData(0, 0, W, H).data; let rgb = new Float32Array(W * H * 3), alpha = new Float32Array(W * H), transparent = false;
    for (let i = 0, j = 0, k = 0; i < rgba.length; i += 4, j += 3, k++) {
      rgb[j] = rgba[i]; rgb[j + 1] = rgba[i + 1]; rgb[j + 2] = rgba[i + 2]; alpha[k] = rgba[i + 3]; if (rgba[i + 3] < 128) transparent = true;
    }
    if (!transparent) alpha = null;
    const sc = maxSide / Math.max(W, H);
    if (sc < 1) {
      const w = Math.round(W * sc), h = Math.round(H * sc);
      rgb = roundAll(resize(rgb, W, H, w, h, 3)); if (alpha) alpha = roundAll(resize(alpha, W, H, w, h, 1));
      return { data: rgb, alpha, w, h };
    }
    return { data: rgb, alpha, w: W, h: H };
  }
  const roundAll = a => { for (let i = 0; i < a.length; i++) a[i] = Math.min(255, Math.max(0, Math.round(a[i]))); return a; };

  // ---------- binary morphology (masks are Uint8Array of 0/1; pixels outside the image are ignored, as in OpenCV) ----------
  function morph(m, w, h, kern, kw, kh, erode) {
    const out = new Uint8Array(w * h), ay = (kh / 2) | 0, ax = (kw / 2) | 0, pts = [];
    for (let i = 0; i < kh; i++) for (let j = 0; j < kw; j++) if (kern[i * kw + j]) pts.push([i - ay, j - ax]);
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
      let v = erode ? 1 : 0;
      for (const [dy, dx] of pts) {
        const yy = y + dy, xx = x + dx; if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue;
        const p = m[yy * w + xx]; if (erode) { if (!p) { v = 0; break; } } else if (p) { v = 1; break; }
      }
      out[y * w + x] = v;
    }
    return out;
  }
  const rect = k => new Uint8Array(k * k).fill(1);
  function ellipse(k) {             // cv2.getStructuringElement(MORPH_ELLIPSE, (k, k))
    const e = new Uint8Array(k * k), r = (k / 2) | 0, c = (k / 2) | 0, inv = r ? 1 / (r * r) : 0;
    const rint = v => { const f = Math.floor(v), d = v - f; return d > 0.5 ? f + 1 : d < 0.5 ? f : (f % 2 === 0 ? f : f + 1); };
    for (let i = 0; i < k; i++) {
      const dy = i - r; if (Math.abs(dy) > r) continue;
      const dx = rint(c * Math.sqrt((r * r - dy * dy) * inv)), j1 = Math.max(c - dx, 0), j2 = Math.min(c + dx + 1, k);
      for (let j = j1; j < j2; j++) e[i * k + j] = 1;
    }
    return e;
  }
  const erode = (m, w, h, kern, k) => morph(m, w, h, kern, k, k, true), dilate = (m, w, h, kern, k) => morph(m, w, h, kern, k, k, false);
  // largest connected blob (conn = 4 or 8)
  function largest(m, w, h, conn) {
    const lab = new Int32Array(w * h), q = new Int32Array(w * h); let best = 0, bestN = 0, cur = 0;
    const nb = conn === 8 ? [[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 1], [1, -1], [1, 0], [1, 1]] : [[-1, 0], [0, -1], [0, 1], [1, 0]];
    for (let i = 0; i < w * h; i++) {
      if (!m[i] || lab[i]) continue; cur++; let head = 0, tail = 0, n = 0; q[tail++] = i; lab[i] = cur;
      while (head < tail) { const p = q[head++]; n++; const x = p % w, y = (p / w) | 0;
        for (const [dy, dx] of nb) { const yy = y + dy, xx = x + dx; if (yy < 0 || yy >= h || xx < 0 || xx >= w) continue; const r = yy * w + xx; if (m[r] && !lab[r]) { lab[r] = cur; q[tail++] = r; } } }
      if (n > bestN) { bestN = n; best = cur; }
    }
    const out = new Uint8Array(w * h); if (best) for (let i = 0; i < w * h; i++) out[i] = lab[i] === best ? 1 : 0;
    return { mask: out, n: cur };
  }
  function fillHoles(m, w, h) {      // like drawing the filled outer contour
    const bg = new Uint8Array(w * h), q = new Int32Array(w * h); let head = 0, tail = 0;
    const push = p => { if (!m[p] && !bg[p]) { bg[p] = 1; q[tail++] = p; } };
    for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); } for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
    while (head < tail) { const p = q[head++], x = p % w, y = (p / w) | 0;
      if (x > 0) push(p - 1); if (x < w - 1) push(p + 1); if (y > 0) push(p - w); if (y < h - 1) push(p + w); }
    const out = new Uint8Array(w * h); for (let i = 0; i < w * h; i++) out[i] = bg[i] ? 0 : 1; return out;
  }
  // mask of an already segmented tongue (transparent PNG, or plain white / black background): mask_of() of dataset v2
  function maskOf(img) {
    const { data, alpha, w, h } = img; let m = new Uint8Array(w * h), kind;
    if (alpha) { for (let i = 0; i < w * h; i++) m[i] = alpha[i] > 127 ? 1 : 0; kind = 'alpha'; }
    else {
      const b = [[], [], []], add = i => { b[0].push(data[i * 3]); b[1].push(data[i * 3 + 1]); b[2].push(data[i * 3 + 2]); };
      for (let y = 0; y < 6; y++) for (let x = 0; x < w; x++) add(y * w + x);
      for (let y = h - 6; y < h; y++) for (let x = 0; x < w; x++) add(y * w + x);
      for (let y = 0; y < h; y++) for (let x = 0; x < 6; x++) add(y * w + x);
      for (let y = 0; y < h; y++) for (let x = w - 6; x < w; x++) add(y * w + x);
      const med = b.map(a => { a.sort((u, v) => u - v); const n = a.length; return n % 2 ? a[(n - 1) / 2] : (a[n / 2 - 1] + a[n / 2]) / 2; });
      if (Math.min(...med) > 225) { kind = 'white'; for (let i = 0; i < w * h; i++) m[i] = Math.min(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]) < 232 ? 1 : 0; }
      else if (Math.max(...med) < 40) { kind = 'black'; for (let i = 0; i < w * h; i++) m[i] = Math.max(data[i * 3], data[i * 3 + 1], data[i * 3 + 2]) > 38 ? 1 : 0; }
      else return { mask: null, kind: 'photo' };
    }
    m = dilate(erode(m, w, h, rect(5), 5), w, h, rect(5), 5);                      // opening 5x5
    const L = largest(m, w, h, 8); if (!L.n) return { mask: null, kind };
    m = erode(dilate(L.mask, w, h, rect(9), 9), w, h, rect(9), 9);                  // closing 9x9
    m = erode(fillHoles(m, w, h), w, h, rect(3), 3);
    return { mask: m, kind };
  }

  // ---------- resizing ----------
  function resizeCubic(src, sw, sh, dw, dh, c) {        // cv2 INTER_CUBIC (a = -0.75), border replicated
    const A = -0.75, wts = t => { const w0 = ((A * (t + 1) - 5 * A) * (t + 1) + 8 * A) * (t + 1) - 4 * A, w1 = ((A + 2) * t - (A + 3)) * t * t + 1,
      w2 = ((A + 2) * (1 - t) - (A + 3)) * (1 - t) * (1 - t) + 1; return [w0, w1, w2, 1 - w0 - w1 - w2]; };
    const tab = (sn, dn) => { const s = sn / dn, r = []; for (let d = 0; d < dn; d++) { const f = (d + 0.5) * s - 0.5, i = Math.floor(f);
      r.push({ idx: [-1, 0, 1, 2].map(k => Math.min(sn - 1, Math.max(0, i + k))), w: wts(f - i) }); } return r; };
    const tx = tab(sw, dw), ty = tab(sh, dh), tmp = new Float32Array(dw * sh * c), out = new Float32Array(dw * dh * c);
    for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let v = 0; for (let j = 0; j < 4; j++) v += src[(y * sw + tx[x].idx[j]) * c + k] * tx[x].w[j]; tmp[(y * dw + x) * c + k] = v; }
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let v = 0; for (let j = 0; j < 4; j++) v += tmp[(ty[y].idx[j] * dw + x) * c + k] * ty[y].w[j]; out[(y * dw + x) * c + k] = v; }
    return out;
  }
  // Pillow Image.resize(..., BILINEAR) for 8-bit images: triangle filter widened by the scale, fixed-point weights,
  // horizontal pass then vertical pass with 8-bit rounding in between
  function resizePIL(src, sw, sh, dw, dh, c) {
    const PB = 22, ONE = 2 ** PB, HALF = 2 ** (PB - 1);
    const coeffs = (inN, outN) => {
      const scale = inN / outN, fs = Math.max(scale, 1), support = 1.0 * fs, list = [];
      for (let o = 0; o < outN; o++) {
        const center = (o + 0.5) * scale; let x0 = Math.trunc(center - support + 0.5); if (x0 < 0) x0 = 0;
        let x1 = Math.trunc(center + support + 0.5); if (x1 > inN) x1 = inN; const ws = []; let tot = 0;
        for (let x = 0; x < x1 - x0; x++) { const t = Math.abs((x + x0 - center + 0.5) / fs), wv = t < 1 ? 1 - t : 0; ws.push(wv); tot += wv; }
        list.push({ x0, k: ws.map(v => { const n = tot ? v / tot : 0; return n < 0 ? Math.trunc(n * ONE - 0.5) : Math.trunc(n * ONE + 0.5); }) });
      }
      return list;
    };
    const clip = v => { v = Math.floor(v / ONE); return v < 0 ? 0 : v > 255 ? 255 : v; };
    const cx = coeffs(sw, dw), cy = coeffs(sh, dh), tmp = new Float32Array(dw * sh * c), out = new Float32Array(dw * dh * c);
    for (let y = 0; y < sh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let ss = HALF; const { x0, k: kk } = cx[x]; for (let j = 0; j < kk.length; j++) ss += src[(y * sw + x0 + j) * c + k] * kk[j]; tmp[(y * dw + x) * c + k] = clip(ss); }
    for (let y = 0; y < dh; y++) for (let x = 0; x < dw; x++) for (let k = 0; k < c; k++) {
      let ss = HALF; const { x0, k: kk } = cy[y]; for (let j = 0; j < kk.length; j++) ss += tmp[((x0 + j) * dw + x) * c + k] * kk[j]; out[(y * dw + x) * c + k] = clip(ss); }
    return out;
  }
  // JPEG round trip in the browser's encoder (quality q)
  async function jpegRoundTrip(rgb, w, h, q) {
    const cv = document.createElement('canvas'); cv.width = w; cv.height = h; const ctx = cv.getContext('2d', { willReadFrequently: true });
    const id = ctx.createImageData(w, h); for (let i = 0; i < w * h; i++) { id.data[i * 4] = rgb[i * 3]; id.data[i * 4 + 1] = rgb[i * 3 + 1]; id.data[i * 4 + 2] = rgb[i * 3 + 2]; id.data[i * 4 + 3] = 255; }
    ctx.putImageData(id, 0, 0);
    const blob = await new Promise(r => cv.toBlob(r, 'image/jpeg', q));
    const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none' }); ctx.clearRect(0, 0, w, h); ctx.drawImage(bmp, 0, 0);
    const d = ctx.getImageData(0, 0, w, h).data, out = new Float32Array(w * h * 3);
    for (let i = 0; i < w * h; i++) { out[i * 3] = d[i * 4]; out[i * 3 + 1] = d[i * 4 + 1]; out[i * 3 + 2] = d[i * 4 + 2]; }
    return out;
  }
  // dataset-v2 harmonisation: erode the mask by 3 % of the tongue size, crop with 6 % margin, tongue to 128 px and back to
  // 256 px (cubic), JPEG quality-80 round trip, black background
  async function harmonise(img, mask, cfg) {
    const { data, w, h } = img; let x0 = w, x1 = -1, y0 = h, y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (mask[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    const side0 = Math.max(y1 - y0, x1 - x0), k = Math.max(3, Math.trunc(0.03 * side0)) | 1;
    const m = erode(mask, w, h, ellipse(k), k);
    x0 = w; x1 = -1; y0 = h; y1 = -1;
    for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) if (m[y * w + x]) { if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y; }
    if (x1 < 0) return null;
    const bw = x1 - x0 + 1, bh = y1 - y0 + 1, side = Math.trunc(Math.max(bh, bw) * (1 + 2 * 0.06)), oy = Math.trunc((side - bh) / 2), ox = Math.trunc((side - bw) / 2);
    const can = new Float32Array(side * side * 3), cm = new Uint8Array(side * side);
    for (let y = 0; y < bh; y++) for (let x = 0; x < bw; x++) {
      const si = (y + y0) * w + x + x0, di = (y + oy) * side + x + ox, v = m[si];
      can[di * 3] = data[si * 3] * v; can[di * 3 + 1] = data[si * 3 + 1] * v; can[di * 3 + 2] = data[si * 3 + 2] * v; cm[di] = v;
    }
    const S = cfg.harmonSmall, B = cfg.harmonSize;
    const small = roundAll(resizeArea(can, side, side, S, S, 3)), sm = resizeNearest(cm, side, side, S, S);
    const big = roundAll(resizeCubic(small, S, S, B, B, 3)), bm = resizeNearest(sm, S, S, B, B);
    const jp = await jpegRoundTrip(big, B, B, cfg.jpegQuality);
    for (let i = 0; i < B * B; i++) if (!bm[i]) jp[i * 3] = jp[i * 3 + 1] = jp[i * 3 + 2] = 0;
    return jp;
  }
  function draw(canvas, data, w, h, c = 3, scale = 1) {
    canvas.width = w; canvas.height = h; const ctx = canvas.getContext('2d'), id = ctx.createImageData(w, h);
    for (let i = 0; i < w * h; i++) {
      if (c === 3) { id.data[i * 4] = data[i * 3]; id.data[i * 4 + 1] = data[i * 3 + 1]; id.data[i * 4 + 2] = data[i * 3 + 2]; }
      else { const v = data[i] * scale; id.data[i * 4] = id.data[i * 4 + 1] = id.data[i * 4 + 2] = v; }
      id.data[i * 4 + 3] = 255;
    }
    ctx.putImageData(id, 0, 0);
  }
  // keep the largest 4-connected blob and fill its holes (like the Python "polish" step)
  function polish(mask, w, h) {
    const lab = new Int32Array(w * h), q = new Int32Array(w * h); let best = 0, bestN = 0, cur = 0;
    for (let i = 0; i < w * h; i++) {
      if (!mask[i] || lab[i]) continue; cur++; let head = 0, tail = 0, n = 0; q[tail++] = i; lab[i] = cur;
      while (head < tail) { const p = q[head++]; n++; const x = p % w, y = (p / w) | 0;
        if (x > 0 && mask[p - 1] && !lab[p - 1]) { lab[p - 1] = cur; q[tail++] = p - 1; }
        if (x < w - 1 && mask[p + 1] && !lab[p + 1]) { lab[p + 1] = cur; q[tail++] = p + 1; }
        if (y > 0 && mask[p - w] && !lab[p - w]) { lab[p - w] = cur; q[tail++] = p - w; }
        if (y < h - 1 && mask[p + w] && !lab[p + w]) { lab[p + w] = cur; q[tail++] = p + w; } }
      if (n > bestN) { bestN = n; best = cur; }
    }
    const out = new Uint8Array(w * h); if (!best) return out;
    for (let i = 0; i < w * h; i++) out[i] = lab[i] === best ? 1 : 0;
    // fill holes: flood the background from the border; whatever is not reached is inside the tongue
    const bg = new Uint8Array(w * h); let head = 0, tail = 0;
    const push = p => { if (!out[p] && !bg[p]) { bg[p] = 1; q[tail++] = p; } };
    for (let x = 0; x < w; x++) { push(x); push((h - 1) * w + x); } for (let y = 0; y < h; y++) { push(y * w); push(y * w + w - 1); }
    while (head < tail) { const p = q[head++], x = p % w, y = (p / w) | 0;
      if (x > 0) push(p - 1); if (x < w - 1) push(p + 1); if (y > 0) push(p - w); if (y < h - 1) push(p + w); }
    for (let i = 0; i < w * h; i++) out[i] = bg[i] ? 0 : 1;
    return out;
  }
  function laplacianVar(gray, w, h) {
    let s = 0, s2 = 0, n = 0;
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x, v = gray[i - 1] + gray[i + 1] + gray[i - w] + gray[i + w] - 4 * gray[i]; s += v; s2 += v * v; n++;
    }
    const m = s / n; return s2 / n - m * m;
  }
  return { resize, resizeNearest, resizePIL, padSquare, fileToRGB, draw, polish, laplacianVar, maskOf, harmonise, roundAll,
           _t: { resizeCubic, resizeArea, ellipse, erode } };   // _t: used by the automated checks only
})();
