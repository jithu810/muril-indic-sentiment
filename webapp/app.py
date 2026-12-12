"""FastAPI demo site: loads the fine-tuned MuRIL model once and serves predictions + a web UI.

Run from the project folder:   python -m webapp          (then open http://127.0.0.1:8000)
Optional env vars: MSC_PORT (default 8000), MSC_USE_NER=0 to skip the IndicNER download attempt.
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from fastapi import FastAPI, HTTPException  # noqa: E402
from fastapi.responses import FileResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel, Field  # noqa: E402

from muril_sentiment.config import ID2LABEL, Paths  # noqa: E402
from muril_sentiment.data import detect_script, load_entity_csv  # noqa: E402
from muril_sentiment.entities import EntityMapper, build_canonical  # noqa: E402
from muril_sentiment.model import SentimentModel  # noqa: E402

STATIC = Path(__file__).resolve().parent / "static"
STATE: dict = {}


def _load_results(paths: Paths) -> dict:
    """Saved evaluation results from notebook 03 (metrics + per-class report)."""
    out: dict = {"metrics": None, "per_class": [], "figures": []}
    metrics_file = paths.results_dir / "test_metrics.json"
    if metrics_file.exists():
        out["metrics"] = json.loads(metrics_file.read_text(encoding="utf-8"))
    report = paths.results_dir / "per_class_report.csv"
    if report.exists():
        with report.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                name = row.get("") or row.get("Unnamed: 0")
                if name in ID2LABEL.values():
                    out["per_class"].append({
                        "label": name,
                        "precision": float(row["precision"]),
                        "recall": float(row["recall"]),
                        "f1": float(row["f1-score"]),
                        "support": int(float(row["support"])),
                    })
    if paths.figures_dir.exists():
        out["figures"] = sorted(p.name for p in paths.figures_dir.glob("*.png"))
    return out


def _separation(points: np.ndarray, groups: np.ndarray, min_size: int = 20) -> float:
    """Mean distance between group centres divided by mean spread inside groups (higher = more separated)."""
    keys = [k for k in set(groups.tolist()) if (groups == k).sum() >= min_size]
    centres = {k: points[groups == k].mean(0) for k in keys}
    within = np.mean([np.linalg.norm(points[groups == k] - centres[k], axis=1).mean() for k in keys])
    between = np.mean([np.linalg.norm(centres[a] - centres[b]) for a in keys for b in keys if a < b])
    return round(float(between / within), 2)


def _load_space(paths: Paths) -> dict | None:
    """Precomputed 3D meaning space (scripts/build_embedding_space.py)."""
    f = paths.results_dir / "embedding_space.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text(encoding="utf-8"))
    proj = {p["layer"]: (np.asarray(p["mean"], dtype=np.float32), np.asarray(p["weights"], dtype=np.float32))
            for p in d["projection"]}
    labels = np.array([p["label"] for p in d["points"]])
    scripts = np.array([p["script"] for p in d["points"]])
    stats = []
    for i, layer in enumerate(d["layers"]):
        xyz = np.array([p["xyz"][i] for p in d["points"]])
        stats.append({"layer": layer, "by_sentiment": _separation(xyz, labels),
                      "by_script": _separation(xyz, scripts),
                      "explained": round(float(sum(d["projection"][i]["explained_variance"])), 3)})
    public = {"layers": d["layers"], "n": d["n"], "stats": stats,
              "points": [{"label": p["label"], "pred": p["pred"], "script": p["script"], "xyz": p["xyz"]}
                         for p in d["points"]]}
    return {"public": public, "proj": proj, "layers": d["layers"]}


def _project(text: str) -> list[list[float]] | None:
    space = STATE.get("space")
    if not space:
        return None
    vecs = STATE["clf"].layer_vectors([text], space["layers"])
    return [[round(float(v), 4) for v in ((vecs[l][0] - space["proj"][l][0]) @ space["proj"][l][1])]
            for l in space["layers"]]


@asynccontextmanager
async def lifespan(app: FastAPI):
    paths = Paths()
    t0 = time.time()
    clf = SentimentModel.load(paths.model_dir)
    dataset_entities = []
    if paths.entity_csv and Path(paths.entity_csv).exists():
        dataset_entities = load_entity_csv(paths.entity_csv)["target_entity"].unique().tolist()
    mapper = EntityMapper(canonical=build_canonical(dataset_entities),
                          use_ner=os.getenv("MSC_USE_NER", "1") != "0")
    clf.predict("warm up")  # first call compiles CUDA kernels; keep it out of the demo timing
    STATE.update(
        clf=clf,
        mapper=mapper,
        space=_load_space(paths),
        results=_load_results(paths),
        info={
            "base_model": "google/muril-base-cased",
            "model_dir": Path(paths.model_dir).name if Path(paths.model_dir).exists() else paths.model_dir,
            "device": torch.cuda.get_device_name(0) if clf.device.type == "cuda" else "CPU",
            "parameters_m": round(sum(p.numel() for p in clf.model.parameters()) / 1e6, 1),
            "vocab_size": clf.tokenizer.vocab_size,
            "labels": list(ID2LABEL.values()),
            "entity_mode": mapper.mode,
            "entity_count": len(mapper.canonical),
            "load_seconds": round(time.time() - t0, 1),
            "dataset": {"train": 104_814, "validation": 13_102, "test": 13_102},
        },
    )
    print(f"[webapp] model ready on {STATE['info']['device']} in {STATE['info']['load_seconds']} s "
          f"| entities: {mapper.mode}")
    yield
    STATE.clear()


app = FastAPI(title="MuRIL Sentiment Demo", lifespan=lifespan)


class PredictIn(BaseModel):
    text: str = Field(min_length=1, max_length=2000)


class BatchIn(BaseModel):
    texts: list[str] = Field(min_length=1, max_length=50)


def _analyse(text: str) -> dict:
    clf: SentimentModel = STATE["clf"]
    t0 = time.perf_counter()
    result = clf.predict(text)[0]
    model_ms = (time.perf_counter() - t0) * 1000
    tokens = clf.tokens(text)
    result.update(
        script=detect_script(text),
        tokens=tokens[:126],
        token_count=len(tokens),
        truncated=len(tokens) > 126,
        entities=STATE["mapper"].mapped_entities(text),
        latency_ms=round((time.perf_counter() - t0) * 1000, 1),
        model_ms=round(model_ms, 1),
    )
    result["space"] = _project(text)  # this sentence's position in the 3D meaning space, per layer
    return result


@app.get("/api/health")
def health():
    return {"ready": "clf" in STATE}


@app.get("/api/info")
def info():
    if "info" not in STATE:
        raise HTTPException(503, "Model is still loading.")
    return {**STATE["info"], **STATE["results"]}


@app.get("/api/space")
def space():
    if not STATE.get("space"):
        raise HTTPException(404, "Meaning space not built yet: run python scripts/build_embedding_space.py")
    return STATE["space"]["public"]


@app.post("/api/predict")
def predict(body: PredictIn):
    text = body.text.strip()
    if not text:
        raise HTTPException(422, "Enter some text to analyse.")
    return _analyse(text)


@app.post("/api/batch")
def batch(body: BatchIn):
    texts = [t.strip() for t in body.texts if t.strip()]
    if not texts:
        raise HTTPException(422, "Enter at least one non-empty line.")
    return {"results": [_analyse(t) for t in texts]}


app.mount("/figures", StaticFiles(directory=str(Paths().figures_dir), check_dir=False), name="figures")
app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")
