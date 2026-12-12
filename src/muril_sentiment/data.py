"""Dataset loading (with an offline local copy) and simple text statistics."""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
from datasets import DatasetDict, load_dataset, load_from_disk

from .config import DATASET_ID, ID2LABEL, Paths

# Unicode blocks -> script name. Used to describe which languages are present.
_SCRIPTS = [
    ("Devanagari (hi/mr/ne/sa)", 0x0900, 0x097F),
    ("Bengali-Assamese (bn/as)", 0x0980, 0x09FF),
    ("Gurmukhi (pa)", 0x0A00, 0x0A7F),
    ("Gujarati (gu)", 0x0A80, 0x0AFF),
    ("Odia (or)", 0x0B00, 0x0B7F),
    ("Tamil (ta)", 0x0B80, 0x0BFF),
    ("Telugu (te)", 0x0C00, 0x0C7F),
    ("Kannada (kn)", 0x0C80, 0x0CFF),
    ("Malayalam (ml)", 0x0D00, 0x0D7F),
    ("Arabic (ur/sd/ks)", 0x0600, 0x06FF),
]


def load_sentiment_dataset(paths: Paths | None = None, refresh: bool = False) -> DatasetDict:
    """Load train/validation/test splits.

    First call downloads from the Hugging Face Hub and saves a copy under
    data/indic_sentiment; later calls read that copy, so no internet is needed.
    """
    paths = (paths or Paths()).ensure()
    local = Path(paths.local_dataset)
    if local.exists() and not refresh:
        return load_from_disk(str(local))
    ds = load_dataset(DATASET_ID)
    ds.save_to_disk(str(local))
    return ds


def load_from_clone(folder: str | Path) -> DatasetDict:
    """Load the dataset from a `git clone` of the Hugging Face dataset repository.

    The repository stores one Parquet file per split under data/.
    """
    folder = Path(folder)
    files = {split: next((folder / "data").glob(f"{split}-*.parquet"))
             for split in ("train", "validation", "test")}
    pointers = [f.name for f in files.values() if f.stat().st_size < 1024]
    if pointers:
        raise RuntimeError(
            f"{pointers} are Git LFS pointer files, not data: git-lfs was missing during the clone. "
            f"Run `git lfs install` and `git -C {folder} lfs pull`, or load with load_dataset(DATASET_ID).")
    return load_dataset("parquet", data_files={k: str(v) for k, v in files.items()})


def to_frame(ds: DatasetDict) -> pd.DataFrame:
    """All splits in one DataFrame with split, label name, script and length columns."""
    frames = []
    for split in ds:
        df = ds[split].to_pandas()
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["label_name"] = df["labels"].map(ID2LABEL)
    df["script"] = df["text"].map(detect_script)
    df["n_chars"] = df["text"].str.len()
    df["n_words"] = df["text"].str.split().str.len()
    return df


def detect_script(text: str) -> str:
    """Dominant writing system of a text (Latin covers English and Romanized text)."""
    counts: dict[str, int] = {}
    latin = 0
    for ch in text:
        cp = ord(ch)
        if ch.isascii():
            latin += ch.isalpha()
            continue
        for name, lo, hi in _SCRIPTS:
            if lo <= cp <= hi:
                counts[name] = counts.get(name, 0) + 1
                break
    if counts:
        best = max(counts, key=counts.get)
        if counts[best] >= latin:
            return best
    return "Latin (English / Romanized)" if latin else "Other"


def load_entity_csv(path: str | Path) -> pd.DataFrame:
    """Bilingual multi-entity CSV: sentence, target_entity, label (POSITIVE/NEGATIVE/NEUTRAL)."""
    df = pd.read_csv(path, encoding="utf-8-sig")
    df["label"] = df["label"].str.upper().str.strip()
    df["script"] = df["sentence"].map(detect_script)
    df["n_targets_in_sentence"] = df.groupby("sentence")["target_entity"].transform("nunique")
    return df


_MENTION = re.compile(r"\s+")


def normalize_text(text: str) -> str:
    """Light cleaning used before inference: trim and collapse whitespace."""
    return _MENTION.sub(" ", str(text)).strip()
