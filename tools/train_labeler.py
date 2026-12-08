"""
Train the auto-label classifier (receipt / chat / code / notes / document / other).

    python tools/train_labeler.py --db INDEX.db --labels labels.json [--split dev]

labels.json is a list of {"file": <path relative to --root, or absolute>, "label": ..., "split": ...}
(the SnapFind test set's ground_truth.json has exactly this shape).

Model: multinomial logistic regression, trained twice:
  * with_clip : text features + the 512-number CLIP picture embedding
  * text_only : text features only (used when picture search is switched off)
L2 strength is picked by 5-fold cross-validation on the training rows only.
Writes snapfind/models/labeler.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from snapfind import db as dbmod  # noqa: E402
from snapfind.extract import FEATURE_NAMES  # noqa: E402
from snapfind.labeler import LABELS, WEIGHTS, features_for_doc  # noqa: E402


def fit(X, y, n_classes, l2, iters=1500, lr=0.5):
    n, d = X.shape
    W = np.zeros((n_classes, d))
    b = np.zeros(n_classes)
    counts = np.bincount(y, minlength=n_classes).astype(float)
    cw = np.where(counts > 0, n / (n_classes * np.maximum(counts, 1)), 0.0)   # balance the classes
    sw = cw[y]
    Y = np.eye(n_classes)[y]
    mW = vW = np.zeros_like(W); mb = vb = np.zeros_like(b)
    for t in range(1, iters + 1):
        Z = X @ W.T + b
        Z -= Z.max(axis=1, keepdims=True)
        P = np.exp(Z); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * sw[:, None] / sw.sum()
        gW = G.T @ X + l2 * W
        gb = G.sum(axis=0)
        # Adam
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW ** 2
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb ** 2
        W -= lr * 0.01 * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * 0.01 * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def predict(W, b, X):
    return (X @ W.T + b).argmax(axis=1)


def train(X, y, n_classes, seed=0):
    mean = X.mean(axis=0)
    std = X.std(axis=0) + 1e-6
    Xs = (X - mean) / std
    rng = np.random.default_rng(seed)
    folds = rng.integers(0, 5, len(y))
    best = None
    for l2 in (1e-3, 1e-2, 3e-2, 1e-1, 3e-1):
        acc = []
        for k in range(5):
            tr, va = folds != k, folds == k
            if va.sum() == 0:
                continue
            W, b = fit(Xs[tr], y[tr], n_classes, l2)
            # balanced accuracy on the held-out fold
            pred = predict(W, b, Xs[va])
            per = [np.mean(pred[y[va] == c] == c) for c in range(n_classes) if (y[va] == c).any()]
            acc.append(np.mean(per))
        score = float(np.mean(acc))
        print(f"   l2={l2:<6} cross-validated balanced accuracy {score:.3f}")
        if best is None or score > best[0]:
            best = (score, l2)
    W, b = fit(Xs, y, n_classes, best[1])
    return dict(mean=mean.tolist(), std=std.tolist(), W=W.tolist(), b=b.tolist(), l2=best[1], cv_balanced_accuracy=best[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--root", default="")
    ap.add_argument("--split", default="dev", help="train only on rows with this split ('all' = every row)")
    ap.add_argument("--out", default=str(WEIGHTS))
    a = ap.parse_args()
    root = Path(a.root or Path(a.labels).parent / "images")
    gt = json.load(open(a.labels))
    conn = dbmod.connect(a.db)
    Xt, Xc, y = [], [], []
    for g in gt:
        if a.split != "all" and g.get("split") != a.split:
            continue
        fp = str(Path(g["file"]) if Path(g["file"]).is_absolute() else (root / g["file"]).resolve())
        rows = conn.execute("SELECT id FROM documents WHERE filepath=? ORDER BY page LIMIT 1", (fp,)).fetchall()
        if not rows:
            continue
        feats, vec = features_for_doc(conn, rows[0][0])
        if vec is None:
            continue
        Xt.append(feats)
        Xc.append(np.concatenate([feats, vec]))
        y.append(LABELS.index(g["label"]))
    y = np.array(y)
    print(f"training rows: {len(y)}  per class: {dict(zip(LABELS, np.bincount(y, minlength=len(LABELS)).tolist()))}")
    print(" with_clip:")
    m1 = train(np.array(Xc), y, len(LABELS))
    print(" text_only:")
    m2 = train(np.array(Xt), y, len(LABELS))
    out = dict(labels=LABELS, feature_names=FEATURE_NAMES, with_clip=m1, text_only=m2, trained_rows=int(len(y)), split=a.split)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
