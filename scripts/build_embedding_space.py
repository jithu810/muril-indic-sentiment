"""Build the 3D "meaning space" shown in the web demo.

For a stratified sample of test sentences, takes MuRIL's sentence vector (mean of token vectors, 768 numbers)
after several layers (0 = token embeddings ... 12 = last layer) and reduces each layer
to 3D with PCA. Every layer is rotated (orthogonal Procrustes) to line up with the last
layer, so the web demo can morph smoothly from layer 0 to layer 12 and the viewer sees
the sentiment clusters form. The per-layer projection is saved too, so a new sentence
can be placed in the same space.

Run once from the project folder:  python scripts/build_embedding_space.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from muril_sentiment.config import ID2LABEL, Paths  # noqa: E402
from muril_sentiment.data import detect_script, load_sentiment_dataset  # noqa: E402
from muril_sentiment.model import SentimentModel  # noqa: E402

N_PER_CLASS = 500
SEED = 7
LAYERS = [0, 2, 4, 6, 8, 10, 12]


def pca3(x: np.ndarray):
    mean = x.mean(axis=0)
    _, s, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt[:3], (s[:3] ** 2 / (s ** 2).sum())


def main() -> None:
    paths = Paths().ensure()
    test = load_sentiment_dataset(paths)["test"].to_pandas()
    sample = (test.groupby("labels", group_keys=False)
                  .apply(lambda g: g.sample(min(N_PER_CLASS, len(g)), random_state=SEED))
                  .sample(frac=1, random_state=SEED).reset_index(drop=True))
    clf = SentimentModel.load(paths.model_dir)

    t0 = time.time()
    vecs = clf.layer_vectors(sample["text"].tolist(), LAYERS)
    preds = clf.predict_proba(sample["text"].tolist()).argmax(1)
    print(f"encoded {len(sample):,} sentences x {len(LAYERS)} layers in {time.time() - t0:.0f} s")

    last = LAYERS[-1]
    m_last, c_last, ev_last = pca3(vecs[last])
    ref = (vecs[last] - m_last) @ c_last.T
    ref /= np.abs(ref).max()

    layers_out, coords_out = [], {}
    for l in LAYERS:
        mean, comps, ev = pca3(vecs[l])
        coords = (vecs[l] - mean) @ comps.T
        scale = float(np.abs(coords).max())
        coords /= scale
        # rotate this layer's 3D coordinates to best match the last layer (orthogonal Procrustes)
        u, _, vt = np.linalg.svd(coords.T @ ref)
        rot = u @ vt
        coords = coords @ rot
        weights = comps.T @ rot / scale                     # 768 x 3: vector -> aligned 3D point
        coords_out[l] = coords
        layers_out.append({"layer": l, "explained_variance": ev.round(4).tolist(),
                           "mean": mean.round(5).tolist(), "weights": weights.round(6).tolist()})
        print(f"layer {l:2d}: 3 axes explain {ev.sum():.1%}")

    out = {
        "description": "MuRIL mean-pooled token vectors per layer, PCA to 3D, aligned to the last layer",
        "n": len(sample),
        "layers": LAYERS,
        "projection": layers_out,
        "points": [
            {"label": ID2LABEL[int(lab)], "pred": ID2LABEL[int(p)], "script": detect_script(txt),
             "xyz": [[round(float(v), 4) for v in coords_out[l][i]] for l in LAYERS]}
            for i, (lab, p, txt) in enumerate(zip(sample["labels"], preds, sample["text"]))
        ],
    }
    target = paths.results_dir / "embedding_space.json"
    target.write_text(json.dumps(out, separators=(",", ":")), encoding="utf-8")
    print(f"saved {target.relative_to(ROOT)} ({target.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
