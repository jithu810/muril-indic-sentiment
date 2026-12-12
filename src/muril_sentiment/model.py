"""Load the fine-tuned MuRIL classifier and run batched predictions."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .config import ID2LABEL
from .data import normalize_text


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@dataclass
class SentimentModel:
    tokenizer: AutoTokenizer
    model: AutoModelForSequenceClassification
    device: torch.device
    max_length: int = 128

    @classmethod
    def load(cls, model_dir: str, device: torch.device | None = None) -> "SentimentModel":
        device = device or pick_device()
        tok = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        if device.type == "cuda":
            model = model.half()  # inference only: fp16 halves memory, same predictions
        return cls(tok, model.to(device).eval(), device)

    @torch.no_grad()
    def predict_proba(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        """Class probabilities, shape (n_texts, 3)."""
        out = []
        for i in range(0, len(texts), batch_size):
            batch = [normalize_text(t) for t in texts[i : i + batch_size]]
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            logits = self.model(**enc).logits.float()
            out.append(torch.softmax(logits, dim=-1).cpu().numpy())
        return np.concatenate(out) if out else np.empty((0, len(ID2LABEL)))

    def predict(self, texts: list[str] | str, batch_size: int = 64) -> list[dict]:
        if isinstance(texts, str):
            texts = [texts]
        probs = self.predict_proba(texts, batch_size)
        return [
            {
                "text": t,
                "sentiment": ID2LABEL[int(p.argmax())],
                "confidence": round(float(p.max()), 4),
                "probabilities": {ID2LABEL[i]: round(float(x), 4) for i, x in enumerate(p)},
            }
            for t, p in zip(texts, probs)
        ]

    @torch.no_grad()
    def layer_vectors(self, texts: list[str], layers: list[int], batch_size: int = 64) -> dict[int, np.ndarray]:
        """Sentence vector after each given layer (0 = embeddings, 12 = last), each (n, 768).

        The vector is the mean of the token vectors (padding excluded). The [CLS] vector alone
        is not used because before layer 1 it is identical for every sentence.
        """
        encoder = getattr(self.model, self.model.base_model_prefix)  # the BERT encoder inside the classifier
        out: dict[int, list[np.ndarray]] = {l: [] for l in layers}
        for i in range(0, len(texts), batch_size):
            batch = [normalize_text(t) for t in texts[i : i + batch_size]]
            enc = self.tokenizer(batch, truncation=True, max_length=self.max_length,
                                 padding=True, return_tensors="pt").to(self.device)
            hidden = encoder(**enc, output_hidden_states=True).hidden_states
            mask = enc["attention_mask"].unsqueeze(-1).float()
            for l in layers:
                pooled = (hidden[l].float() * mask).sum(1) / mask.sum(1)
                out[l].append(pooled.cpu().numpy())
        return {l: np.concatenate(v) for l, v in out.items()}

    def tokens(self, text: str) -> list[str]:
        """WordPiece tokens MuRIL sees for a text (useful to explain tokenization)."""
        return self.tokenizer.tokenize(text)
