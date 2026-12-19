"""Reference pipeline of Smart Disease Predictor - LC (Python twin of web/app.js).

photo -> tongue mask -> harmonisation (same steps as dataset v2) -> 224 px -> H-LCDTNet (ONNX, original + flip) -> decision

Two ways to get the tongue mask, as in the app:
* the photo is already segmented (plain white or black background, e.g. TongueSAM / PS-MobileSAM crops): threshold mask
  (`mask_of`, the same function that built dataset v2);
* an ordinary photo: TongueSeg-MNv3 (the segmentation network of Smart Disease Predictor v1.0).
"""
import io, numpy as np, cv2
from PIL import Image, ImageOps
import onnxruntime as ort

CLASSES = ['Healthy', 'Lung patient', 'Lung cancer']
TAU = 0.65          # stage-2 confidence needed to name a lung pattern (fixed in the H-LCDTNet notebook)


def mask_of(rgb, alpha=None):
    """Mask of an already segmented tongue: transparent PNG, or plain white / black background (dataset v2 code). Returns (mask, kind)."""
    if alpha is not None and (alpha < 128).any():
        m = alpha > 127; kind = 'alpha'
        return _clean(m), kind
    b = np.concatenate([rgb[:6].reshape(-1, 3), rgb[-6:].reshape(-1, 3), rgb[:, :6].reshape(-1, 3), rgb[:, -6:].reshape(-1, 3)])
    med = np.median(b, 0)
    if med.min() > 225: m = rgb.min(2) < 232; kind = 'white'
    elif med.max() < 40: m = rgb.max(2) > 38; kind = 'black'
    else: return None, 'photo'
    return _clean(m), kind


def _clean(m):
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2: return None
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    cnt, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    m2 = np.zeros_like(m); cv2.drawContours(m2, cnt, -1, 1, -1)
    return cv2.erode(m2, np.ones((3, 3), np.uint8))


def _polish(m):
    """Largest 4-connected blob with its holes filled (as IM.polish in the app)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(m.astype(np.uint8), 4)
    if n < 2: return np.zeros_like(m, np.uint8)
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    bg = np.zeros((m.shape[0] + 2, m.shape[1] + 2), np.uint8); inv = (1 - m).astype(np.uint8).copy()
    cv2.floodFill(inv, bg, (0, 0), 2)           # background reachable from the border
    return (inv != 2).astype(np.uint8)


def mask_tongueseg(rgb, seg_sess, n=256):
    """TongueSeg-MNv3 on an ordinary photo (same steps as Smart Disease Predictor v1.0)."""
    h, w = rgb.shape[:2]; s = max(h, w); oy, ox = (s - h) // 2, (s - w) // 2
    big = np.zeros((s, s, 3), np.float32); big[oy:oy + h, ox:ox + w] = rgb
    sq = np.clip(np.round(cv2.resize(big, (n, n), interpolation=cv2.INTER_AREA)), 0, 255)
    logits = seg_sess.run(None, {'image': (sq / 255.0).transpose(2, 0, 1)[None].astype(np.float32)})[0].reshape(n, n)
    m = _polish((logits > 0).astype(np.uint8))
    up = cv2.resize(m.astype(np.float32), (s, s), interpolation=cv2.INTER_LINEAR)
    return (up[oy:oy + h, ox:ox + w] >= 0.5).astype(np.uint8)


def standard(rgb, m, S=256, pad=0.06):
    ys, xs = np.where(m > 0); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    c = rgb[y0:y1, x0:x1] * m[y0:y1, x0:x1, None]; mm = m[y0:y1, x0:x1]
    h, w = c.shape[:2]; side = int(max(h, w) * (1 + 2 * pad))
    can = np.zeros((side, side, 3), np.uint8); cm = np.zeros((side, side), np.uint8)
    oy, ox = (side - h) // 2, (side - w) // 2; can[oy:oy + h, ox:ox + w] = c; cm[oy:oy + h, ox:ox + w] = mm
    return cv2.resize(can, (S, S), interpolation=cv2.INTER_AREA), cv2.resize(cm, (S, S), interpolation=cv2.INTER_NEAREST)


def harmonise(rgb, m):
    """Dataset-v2 harmonisation: erode the mask by 3 % of the tongue size, tongue to 128 px and back to 256 px,
    JPEG quality-80 round trip, black background."""
    ys, xs = np.where(m > 0); side = max(np.ptp(ys), np.ptp(xs))
    k = max(3, int(0.03 * side)) | 1
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    small, sm = standard(rgb, m, S=128)
    big = cv2.resize(small, (256, 256), interpolation=cv2.INTER_CUBIC)
    bm = cv2.resize(sm, (256, 256), interpolation=cv2.INTER_NEAREST)
    buf = io.BytesIO(); Image.fromarray(big).save(buf, 'JPEG', quality=80); big = np.asarray(Image.open(buf).convert('RGB'))
    return (big * bm[..., None]).astype(np.uint8)


def load_rgb(path, max_side=1024):
    """RGB (and alpha, if the file has one), scaled to at most 1024 px on the long side."""
    im = ImageOps.exif_transpose(Image.open(path))
    a = np.asarray(im.convert('RGBA')); rgb, alpha = a[..., :3].copy(), (a[..., 3].copy() if im.mode in ('RGBA', 'LA', 'P') else None)
    s = max_side / max(rgb.shape[:2])
    if s < 1:
        sz = (round(rgb.shape[1] * s), round(rgb.shape[0] * s)); rgb = cv2.resize(rgb, sz, interpolation=cv2.INTER_AREA)
        if alpha is not None: alpha = cv2.resize(alpha, sz, interpolation=cv2.INTER_AREA)
    return rgb, alpha


def decide(p, tau=TAU):
    """Decision of the machine from the three class probabilities (same rule as predict_tongue in the notebook)."""
    if p[0] >= 0.5: return 'healthy'
    q = p[2] / max(p[1] + p[2], 1e-6)
    if max(q, 1 - q) < tau: return 'not_confirmed'
    return 'lung_cancer' if q >= 0.5 else 'lung_patient'


class Machine:
    def __init__(self, cls_path, seg_path=None):
        """seg_path may be left out when every image is an already segmented tongue (e.g. the TongueDx crops)."""
        o = ort.SessionOptions(); o.intra_op_num_threads = 2
        self.cls = ort.InferenceSession(cls_path, o); self.seg = ort.InferenceSession(seg_path, o) if seg_path else None

    def prepare(self, rgb, alpha=None):
        m, kind = mask_of(rgb, alpha)
        if m is None or m.sum() < 0.02 * m.size:
            if self.seg is None: return None, 'photo (no segmentation model loaded)'
            m, kind = mask_tongueseg(rgb, self.seg), 'tongueseg'
        if m.sum() == 0: return None, kind
        return harmonise(rgb, m), kind

    def predict256(self, img256):
        x = np.asarray(Image.fromarray(img256).resize((224, 224), Image.BILINEAR), np.float32)[None]
        return np.mean([self.cls.run(None, {'image': x})[0], self.cls.run(None, {'image': x[:, :, ::-1].copy()})[0]], 0)[0]

    def __call__(self, path):
        h, kind = self.prepare(*load_rgb(path))
        if h is None: return dict(decision='no_tongue', kind=kind)
        p = self.predict256(h)
        return dict(decision=decide(p), kind=kind, p_healthy=float(p[0]), p_lung_patient=float(p[1]), p_lung_cancer=float(p[2]))
