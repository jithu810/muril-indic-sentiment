"""Central configuration: paths, label map and training hyperparameters.

Everything lives inside the project folder, so the project runs from any
location (copy the whole folder and it still works):

    models/muril_sentiment/   fine-tuned MuRIL weights + tokenizer + training logs
    data/indic_sentiment/     sentiment dataset (train / validation / test)
    data/entity/              bilingual multi-entity CSV

Optional overrides: MSC_MODEL_DIR (folder or Hugging Face model id), MSC_ENTITY_CSV.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Label mapping used during fine-tuning (verified against the dataset and the
# saved model: 0 -> positive, 1 -> negative, 2 -> neutral).
ID2LABEL = {0: "POSITIVE", 1: "NEGATIVE", 2: "NEUTRAL"}
LABEL2ID = {v: k for k, v in ID2LABEL.items()}
LABEL_COLORS = {"POSITIVE": "#2e9d5b", "NEGATIVE": "#d0473b", "NEUTRAL": "#7b8794"}

BASE_MODEL = "google/muril-base-cased"
DATASET_ID = "sreejith8100/indic_sentiment_analyzer_cleaned"
HUB_MODEL_ID = "sreejith8100/indian_output"  # same weights, published on the Hub
NER_MODEL_ID = "ai4bharat/IndicNER"


LOCAL_MODEL_DIR = PROJECT_ROOT / "models" / "muril_sentiment"
LOCAL_ENTITY_CSV = PROJECT_ROOT / "data" / "entity" / "kerala_ministers_multientity_bilingual_utf8.csv"


def _default_model_dir() -> str:
    if os.getenv("MSC_MODEL_DIR"):
        return os.environ["MSC_MODEL_DIR"]
    # local copy first; the same weights on the Hub only if the folder is missing
    return str(LOCAL_MODEL_DIR) if (LOCAL_MODEL_DIR / "config.json").exists() else HUB_MODEL_ID


@dataclass
class Paths:
    data_dir: Path = PROJECT_ROOT / "data"
    local_dataset: Path = PROJECT_ROOT / "data" / "indic_sentiment"
    results_dir: Path = PROJECT_ROOT / "results"
    figures_dir: Path = PROJECT_ROOT / "results" / "figures"
    demo_output_dir: Path = PROJECT_ROOT / "outputs" / "training_demo"
    model_dir: str = field(default_factory=_default_model_dir)
    entity_csv: str = field(default_factory=lambda: os.getenv("MSC_ENTITY_CSV", str(LOCAL_ENTITY_CSV)))

    def ensure(self) -> "Paths":
        for p in (self.data_dir, self.results_dir, self.figures_dir):
            p.mkdir(parents=True, exist_ok=True)
        return self


@dataclass
class TrainConfig:
    """Hyperparameters of the final training run (Colab GPU, ~2 h 12 min)."""

    model_name: str = BASE_MODEL
    num_labels: int = 3
    max_length: int = 128
    learning_rate: float = 2e-5
    batch_size: int = 16
    num_epochs: int = 3
    weight_decay: float = 0.01
    warmup_ratio: float = 0.0
    seed: int = 42
    logging_steps: int = 100


@dataclass
class DemoTrainConfig(TrainConfig):
    """Short run that fits a 4 GB laptop GPU, for a live demonstration only.

    Freezing the word-embedding matrix (197,285 x 768 = 151 M parameters)
    removes most of the optimizer memory, so training fits in ~2-3 GB.
    """

    learning_rate: float = 5e-5   # higher than the real run so the loss visibly drops in 100 steps
    batch_size: int = 8
    num_epochs: int = 1
    max_steps: int = 100
    train_samples: int = 2000
    eval_samples: int = 500
    logging_steps: int = 5
    freeze_embeddings: bool = True
