# -*- coding: utf-8 -*-
"""VoltRAB ablation helpers: dataset building, offline augmentation (Roboflow re-implementation),
and operating-point evaluation identical to the deployed backend (letterbox 114, conf>=0.50,
class-wise NMS IoU 0.40, greedy matching IoU>=0.5)."""
import os, glob, json, shutil, random, hashlib, zipfile
import numpy as np, cv2

NAMES = ['saklar ganda', 'saklar tunggal', 'stop kontak', 'titik lampu']  # 0 SG, 1 ST, 2 SK, 3 TL

# ---------------------------------------------------------------- dataset
def unzip(zp, dst):
    if os.path.isdir(dst) and glob.glob(dst + '/**/data.yaml', recursive=True):
        return glob.glob(dst + '/**/data.yaml', recursive=True)[0]
    os.makedirs(dst, exist_ok=True)
    zipfile.ZipFile(zp).extractall(dst)
    return glob.glob(dst + '/**/data.yaml', recursive=True)[0]

def split_dir(yaml_path, split):
    return os.path.join(os.path.dirname(yaml_path), split)

def label_counts(d):
    c = [0, 0, 0, 0]; n = 0
    for f in glob.glob(d + '/labels/*.txt'):
        n += 1
        for l in _read_labels(f): c[l[0]] += 1
    return n, c

def labels_signature(d):
    """Sorted multiset of label files' contents (file names may differ between exports)."""
    sig = sorted(hashlib.md5(open(f, 'rb').read().strip()).hexdigest() for f in glob.glob(d + '/labels/*.txt'))
    return hashlib.md5(''.join(sig).encode()).hexdigest()

def write_yaml(root):
    with open(root + '/data.yaml', 'w') as f:
        f.write('path: %s\ntrain: train/images\nval: valid/images\ntest: test/images\nnc: 4\nnames: %s\n' % (root, NAMES))
    return root + '/data.yaml'

def copy_split(src_split, dst_split):
    for sub in ('images', 'labels'):
        os.makedirs(dst_split + '/' + sub, exist_ok=True)
        for f in glob.glob(src_split + '/' + sub + '/*'):
            shutil.copy(f, dst_split + '/' + sub + '/')

def make_plain(src_yaml, root):
    """Copy an exported dataset into root with an absolute-path data.yaml."""
    if os.path.exists(root + '/data.yaml'): return root + '/data.yaml'
    for sp in ('train', 'valid', 'test'): copy_split(split_dir(src_yaml, sp), root + '/' + sp)
    return write_yaml(root)

# ---------------------------------------------------------------- augmentation
def _read_labels(p):
    """YOLO labels; polygon rows (class x1 y1 x2 y2 ...) are converted to their bounding box,
    as Ultralytics does for detection training."""
    out = []
    if os.path.exists(p):
        for ln in open(p):
            v = ln.split()
            if len(v) == 5:
                out.append([int(v[0])] + [float(x) for x in v[1:]])
            elif len(v) >= 7 and len(v) % 2 == 1:
                xs = [float(x) for x in v[1::2]]; ys = [float(y) for y in v[2::2]]
                x0, x1, y0, y1 = max(0, min(xs)), min(1, max(xs)), max(0, min(ys)), min(1, max(ys))
                out.append([int(v[0]), (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])
    return out

def _write_labels(p, lab):
    with open(p, 'w') as f:
        for c, x, y, w, h in lab: f.write('%d %.6f %.6f %.6f %.6f\n' % (c, x, y, w, h))

def make_square_white(src_yaml, root, S=1280):
    """Re-create Roboflow 'Fit (white edges) in SxS' from a 'fit within' export: centre the image
    on a white SxS canvas and shift/scale labels. Polygons become boxes."""
    if os.path.exists(root + '/data.yaml'): return root + '/data.yaml'
    for sp in ('train', 'valid', 'test'):
        d = split_dir(src_yaml, sp); os.makedirs(root + '/' + sp + '/images', exist_ok=True); os.makedirs(root + '/' + sp + '/labels', exist_ok=True)
        for ip in sorted(glob.glob(d + '/images/*')):
            stem = os.path.splitext(os.path.basename(ip))[0]; img = cv2.imread(ip); h, w = img.shape[:2]
            sc = min(S / w, S / h)
            if abs(sc - 1) > 1e-6: img = cv2.resize(img, (int(round(w * sc)), int(round(h * sc))), interpolation=cv2.INTER_AREA); h, w = img.shape[:2]
            top, left = (S - h) // 2, (S - w) // 2
            can = np.full((S, S, 3), 255, np.uint8); can[top:top + h, left:left + w] = img
            cv2.imwrite('%s/%s/images/%s.jpg' % (root, sp, stem), can, [cv2.IMWRITE_JPEG_QUALITY, 95])
            lab = [[c, (x * w + left) / S, (y * h + top) / S, bw * w / S, bh * h / S] for c, x, y, bw, bh in _read_labels(d + '/labels/' + stem + '.txt')]
            _write_labels('%s/%s/labels/%s.txt' % (root, sp, stem), lab)
    return write_yaml(root)

def augment_once(img, labels, rng):
    """One Roboflow-like output: flip H/V, rot90 {none,CW,CCW,180}, grayscale 15%,
    brightness +-15%, blur up to 1 px, salt-and-pepper noise up to 0.97% of pixels."""
    im = img.copy(); lab = [l[:] for l in labels]
    if rng.random() < 0.5:
        im = im[:, ::-1]; lab = [[c, 1 - x, y, w, h] for c, x, y, w, h in lab]
    if rng.random() < 0.5:
        im = im[::-1, :]; lab = [[c, x, 1 - y, w, h] for c, x, y, w, h in lab]
    r = rng.choice(['none', 'cw', 'ccw', '180'])
    if r == 'cw':
        im = cv2.rotate(np.ascontiguousarray(im), cv2.ROTATE_90_CLOCKWISE); lab = [[c, 1 - y, x, h, w] for c, x, y, w, h in lab]
    elif r == 'ccw':
        im = cv2.rotate(np.ascontiguousarray(im), cv2.ROTATE_90_COUNTERCLOCKWISE); lab = [[c, y, 1 - x, h, w] for c, x, y, w, h in lab]
    elif r == '180':
        im = cv2.rotate(np.ascontiguousarray(im), cv2.ROTATE_180); lab = [[c, 1 - x, 1 - y, w, h] for c, x, y, w, h in lab]
    im = np.ascontiguousarray(im)
    if rng.random() < 0.15:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); im = cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    b = rng.uniform(-0.15, 0.15)
    im = np.clip(im.astype(np.float32) + b * 255.0, 0, 255).astype(np.uint8)
    sigma = rng.uniform(0, 1.0)
    if sigma > 0.05: im = cv2.GaussianBlur(im, (0, 0), sigmaX=sigma)
    frac = rng.uniform(0, 0.0097)
    if frac > 0:
        h, w = im.shape[:2]; n = int(frac * h * w)
        ys = rng.integers(0, h, n) if hasattr(rng, 'integers') else np.array([rng.randrange(h) for _ in range(n)])
        xs = rng.integers(0, w, n) if hasattr(rng, 'integers') else np.array([rng.randrange(w) for _ in range(n)])
        vals = (np.array([rng.random() < 0.5 for _ in range(n)]) * 255).astype(np.uint8)
        im[ys, xs] = vals[:, None]
    return im, lab

class _Rng:
    def __init__(self, seed): self.r = random.Random(seed); self.n = np.random.default_rng(seed)
    def random(self): return self.r.random()
    def uniform(self, a, b): return self.r.uniform(a, b)
    def choice(self, s): return self.r.choice(s)
    def integers(self, lo, hi, n): return self.n.integers(lo, hi, n)

def make_augmented(src_yaml, root, outputs=3, seed=2026):
    """Train split -> `outputs` augmented copies per image; valid/test copied unchanged."""
    if os.path.exists(root + '/data.yaml'): return root + '/data.yaml'
    rng = _Rng(seed)
    tr = split_dir(src_yaml, 'train')
    os.makedirs(root + '/train/images', exist_ok=True); os.makedirs(root + '/train/labels', exist_ok=True)
    for ip in sorted(glob.glob(tr + '/images/*')):
        stem = os.path.splitext(os.path.basename(ip))[0]
        img = cv2.imread(ip); lab = _read_labels(tr + '/labels/' + stem + '.txt')
        for k in range(outputs):
            im2, lab2 = augment_once(img, lab, rng)
            cv2.imwrite('%s/train/images/%s_aug%d.jpg' % (root, stem, k), im2, [cv2.IMWRITE_JPEG_QUALITY, 95])
            _write_labels('%s/train/labels/%s_aug%d.txt' % (root, stem, k), lab2)
    for sp in ('valid', 'test'): copy_split(split_dir(src_yaml, sp), root + '/' + sp)
    return write_yaml(root)

# ---------------------------------------------------------------- operating-point evaluation
def letterbox(frame, size):
    in_h, in_w = size; h, w = frame.shape[:2]
    s = min(in_w / w, in_h / h); nw, nh = int(round(w * s)), int(round(h * s))
    left, top = int(round((in_w - nw) / 2 - 0.1)), int(round((in_h - nh) / 2 - 0.1))
    rs = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_LINEAR) if (nw, nh) != (w, h) else frame
    c = np.full((in_h, in_w, 3), 114, dtype=np.uint8); c[top:top + nh, left:left + nw] = rs
    return c, s, left, top

def detect(sess, img, S, conf=0.50, iou=0.40):
    can, sc, pl, pt = letterbox(img, (S, S))
    blob = cv2.dnn.blobFromImage(can, 1 / 255.0, (S, S), swapRB=True, crop=False)
    P = np.squeeze(sess.run(None, {sess.get_inputs()[0].name: blob})[0]).T
    sc_all = P[:, 4:]; cls = sc_all.argmax(1); cf = sc_all.max(1); keep = cf >= conf
    out = []
    for c in sorted(set(cls[keep].tolist())):
        idx = np.where(keep & (cls == c))[0]
        bx = [[int(v) for v in [(P[i, 0] - P[i, 2] / 2 - pl) / sc, (P[i, 1] - P[i, 3] / 2 - pt) / sc, P[i, 2] / sc, P[i, 3] / sc]] for i in idx]
        k = cv2.dnn.NMSBoxes(bx, [float(cf[i]) for i in idx], conf, iou)
        for j in np.array(k).flatten()[:300]:
            i = idx[j]
            out.append((int(c), float(cf[i]), [float((P[i, 0] - P[i, 2] / 2 - pl) / sc), float((P[i, 1] - P[i, 3] / 2 - pt) / sc), float(P[i, 2] / sc), float(P[i, 3] / sc)]))
    return out

def _iou(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0])); ih = max(0, min(ay2, by2) - max(a[1], b[1])); i = iw * ih
    return i / (a[2] * a[3] + b[2] * b[3] - i + 1e-9)

def eval_operating_point(onnx_path, test_dir, S=1024, conf=0.50, nms=0.40, match_iou=0.5):
    import onnxruntime as ort
    sess = ort.InferenceSession(onnx_path, providers=['CPUExecutionProvider'])
    M = np.zeros((5, 5), int)   # rows: predicted class (4 = none/missed); cols: reference class (4 = background)
    per_image = {}
    for ip in sorted(glob.glob(test_dir + '/images/*')):
        img = cv2.imread(ip); h, w = img.shape[:2]
        stem = os.path.splitext(os.path.basename(ip))[0]
        gt = [(c, [(x - bw / 2) * w, (y - bh / 2) * h, bw * w, bh * h]) for c, x, y, bw, bh in _read_labels(test_dir + '/labels/' + stem + '.txt')]
        pr = sorted(detect(sess, img, S, conf, nms), key=lambda z: -z[1]); used = set(); Mi = np.zeros((5, 5), int)
        for c, s, b in pr:
            best, bj = match_iou, -1
            for j, (gc, gb) in enumerate(gt):
                if j in used: continue
                v = _iou(b, gb)
                if v >= best: best, bj = v, j
            if bj >= 0: used.add(bj); Mi[c, gt[bj][0]] += 1
            else: Mi[c, 4] += 1
        for j, (gc, gb) in enumerate(gt):
            if j not in used: Mi[4, gc] += 1
        M += Mi
        key = stem.split('_jpg')[0].split('_png')[0]
        per_image[key] = {'pred_counts': [int(sum(1 for p in pr if p[0] == k)) for k in range(4)],
                          'ref_counts': [int(sum(1 for g in gt if g[0] == k)) for k in range(4)], 'M': Mi.tolist()}
    tp = np.diag(M)[:4]; fp = M[:4].sum(1) - tp; fn = M[:, :4].sum(0) - tp
    with np.errstate(invalid='ignore', divide='ignore'):
        Pc = tp / (tp + fp); Rc = tp / (tp + fn)
    res = {'M': M.tolist(), 'P_class': [None if np.isnan(v) else float(v) for v in Pc], 'R_class': [float(v) for v in Rc],
           'P_macro': float(np.nanmean(Pc)), 'R_macro': float(np.mean(Rc)),
           'P_micro': float(tp.sum() / max(1, tp.sum() + fp.sum())), 'R_micro': float(tp.sum() / max(1, tp.sum() + fn.sum())),
           'correct': int(tp.sum()), 'n_pred': int(M[:4].sum()), 'n_ref': int(M[:, :4].sum()), 'bg_fp': int(M[:4, 4].sum()),
           'pred_counts': [int(v) for v in M[:4].sum(1)], 'per_image': per_image}
    return res
