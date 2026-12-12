"""Entity-aware layer: IndicNER finds names, fuzzy matching maps them to one canonical form."""
from __future__ import annotations

import torch
from rapidfuzz import fuzz, process
from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

from .config import NER_MODEL_ID

# Canonical entities: English and Malayalam spellings of each person, so that
# "P Rajeev", "Rajeev" and "പി രാജീവ്" all map to the same entry.
CANONICAL_ENTITIES = [
    "V Abdurahiman / വി അബ്ദുറഹിമാൻ",
    "P A Mohamed Riyas / പി എ മുഹമ്മദ് റിയാസ്",
    "P Rajeev / പി രാജീവ്",
    "Saji Cherian / സജി ചെറിയാൻ",
    "Roshy Augustine / റോഷി ഓഗസ്റ്റിൻ",
    "R Bindu / ആർ ബിന്ദു",
    "A K Saseendran / എ കെ സസീന്ദ്രൻ",
    "O R Kelu / ഒ ആർ കെലു",
    "J Chinchurani / ജെ ചിഞ്ചുറാണി",
    "K N Balagopal / കെ എൻ ബാലഗോപാൽ",
    "K Krishnankutty / കെ കൃഷ്ണൻകുട്ടി",
    "Veena George / വീണാ ജോർജ്",
    "Antony Raju / ആന്റണി രാജു",
    "K Rajan / കെ രാജൻ",
    "M B Rajesh / എം ബി രാജേഷ്",
    "Chittayam Gopakumar / ചിറ്റയം ഗോപകുമാർ",
    "K Radhakrishnan / കെ രാധാകൃഷ്ണൻ",
    "Pinarayi Vijayan / പിണറായി വിജയൻ",
    "V Sivankutty / വി ശിവൻകുട്ടി",
    "K K Shailaja / കെ കെ ശൈലജ",
]


def build_canonical(dataset_entities: list[str] | None = None,
                    extra: list[str] | None = None) -> list[str]:
    """Canonical list = entities from the dataset, plus extra names not already covered.

    Entries are "English name / Malayalam name"; two entries with the same English
    name are the same person, and the dataset's spelling wins.
    """
    extra = CANONICAL_ENTITIES if extra is None else extra
    merged: dict[str, str] = {}
    for name in list(dataset_entities or []) + list(extra):
        key = name.split("/")[0].strip().lower()
        merged.setdefault(key, name.strip())
    return sorted(merged.values())


class EntityMapper:
    """Find entities with IndicNER and map them to canonical names.

    IndicNER is a gated model on the Hugging Face Hub (needs a logged-in account
    that accepted its terms). If it cannot be loaded, the mapper falls back to
    fuzzy matching of word spans against the known English/Malayalam names, so
    the demo still runs offline. `mode` tells which path is active.
    """

    def __init__(self, canonical: list[str] | None = None, threshold: int = 70,
                 ner_model: str = NER_MODEL_ID, use_ner: bool = True,
                 fallback_threshold: int = 88):
        self.canonical = canonical or CANONICAL_ENTITIES
        self.threshold = threshold
        self.fallback_threshold = fallback_threshold
        self.ner = None
        self.ner_error: str | None = None
        if use_ner:
            try:
                self.ner = pipeline(
                    "ner",
                    model=AutoModelForTokenClassification.from_pretrained(ner_model),
                    tokenizer=AutoTokenizer.from_pretrained(ner_model, use_fast=True),
                    aggregation_strategy="simple",
                    device=0 if torch.cuda.is_available() else -1,
                )
            except OSError as exc:  # gated / not downloaded / offline
                self.ner_error = str(exc).splitlines()[0]
        # every canonical entry has an English and a Malayalam alias
        self._aliases = {a.strip(): c for c in self.canonical for a in c.split("/") if a.strip()}

    @property
    def mode(self) -> str:
        return "IndicNER + fuzzy mapping" if self.ner else "fuzzy name matching (IndicNER not available)"

    def raw_entities(self, sentence: str) -> list[dict]:
        """Detected entity spans: word, type (PER/LOC/ORG) and score."""
        if self.ner is None:
            return self._scan_names(sentence)
        return [
            {"word": e["word"], "type": e["entity_group"], "score": round(float(e["score"]), 3)}
            for e in self.ner(sentence)
        ]

    def _scan_names(self, sentence: str) -> list[dict]:
        """Fallback: slide 1-4 word windows over the sentence and fuzzy-match known names."""
        words = [w.strip(".,!?;:\"()[]").removesuffix("'s").removesuffix("’s") for w in sentence.split()]
        used = [False] * len(words)
        found = []
        for n in (4, 3, 2, 1):
            for i in range(len(words) - n + 1):
                if any(used[i:i + n]):
                    continue
                span = " ".join(words[i:i + n])
                if len(span) < 4:
                    continue
                match = process.extractOne(span, list(self._aliases), scorer=fuzz.ratio)
                if match and match[1] >= self.fallback_threshold:
                    found.append({"word": span, "type": "PER", "score": round(match[1] / 100, 3)})
                    used[i:i + n] = [True] * n
        return found

    def map_entity(self, text: str) -> tuple[str | None, float]:
        if text in self._aliases:
            return self._aliases[text], 100.0
        match = process.extractOne(text, self.canonical, scorer=fuzz.WRatio)
        if match and match[1] >= self.threshold:
            return match[0], float(match[1])
        return None, float(match[1]) if match else 0.0

    def mapped_entities(self, sentence: str) -> list[dict]:
        """Unique canonical entities found in the sentence."""
        found: dict[str, dict] = {}
        for ent in self.raw_entities(sentence):
            canon, score = self.map_entity(ent["word"])
            if canon and canon not in found:
                found[canon] = {"entity": canon, "detected_as": ent["word"],
                                "type": ent["type"], "match_score": round(score, 1)}
        return list(found.values())
