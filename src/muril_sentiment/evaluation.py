"""Metrics, cached predictions and training-log parsing."""
from __future__ import annotations

import glob
import json
import re
import struct
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_recall_fscore_support)

from .config import ID2LABEL

LABELS = [ID2LABEL[i] for i in sorted(ID2LABEL)]


def compute_metrics(y_true, y_pred) -> dict:
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": round(accuracy_score(y_true, y_pred), 4),
        "f1_weighted": round(f1_score(y_true, y_pred, average="weighted"), 4),
        "f1_macro": round(f, 4),
        "precision_macro": round(p, 4),
        "recall_macro": round(r, 4),
        "n_samples": int(len(y_true)),
    }


def per_class_report(y_true, y_pred) -> pd.DataFrame:
    rep = classification_report(y_true, y_pred, labels=list(range(len(LABELS))),
                                target_names=LABELS, output_dict=True, zero_division=0)
    return pd.DataFrame(rep).T.round(4)


def confusion(y_true, y_pred, normalize: str | None = None) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(len(LABELS))), normalize=normalize)


def save_json(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


# ---------------------------------------------------------------------------
# Training logs: read the TensorBoard event files saved by the Hugging Face
# Trainer, without needing TensorBoard installed.
# ---------------------------------------------------------------------------
_TAG = re.compile(rb"((?:eval|train)/[a-z_]+)")


def _records(path: str):
    data = Path(path).read_bytes()
    i = 0
    while i + 12 <= len(data):
        n = struct.unpack("<Q", data[i:i + 8])[0]
        yield data[i + 12:i + 12 + n]
        i += 12 + n + 4


def _step(rec: bytes) -> int | None:
    if rec[:1] != b"\x09" or rec[9:10] != b"\x10":
        return None
    j, s, sh = 10, 0, 0
    while True:
        c = rec[j]
        s |= (c & 0x7F) << sh
        j += 1
        sh += 7
        if c < 0x80:
            return s


def read_training_logs(runs_dir: str | Path) -> pd.DataFrame:
    """All scalar values (tag, step, value) from every event file in a Trainer runs/ folder."""
    rows = []
    for f in sorted(glob.glob(str(Path(runs_dir) / "*" / "events.out.tfevents.*"))):
        run = Path(f).parent.name
        for rec in _records(f):
            step = _step(rec)
            for m in _TAG.finditer(rec):
                k = rec.find(b"\x15", m.end())
                if 0 <= k - m.end() < 6:
                    val = struct.unpack("<f", rec[k + 1:k + 5])[0]
                    rows.append({"run": run, "file": Path(f).name, "tag": m.group(1).decode(),
                                 "step": step, "value": float(val)})
    return pd.DataFrame(rows)
