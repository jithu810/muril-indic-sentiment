"""End-to-end entity-aware sentiment: one call -> structured output."""
from __future__ import annotations

from .entities import EntityMapper
from .model import SentimentModel


class EntityAwareSentiment:
    def __init__(self, sentiment: SentimentModel, mapper: EntityMapper | None = None):
        self.sentiment = sentiment
        self.mapper = mapper

    def analyze(self, sentence: str) -> dict:
        result = self.sentiment.predict(sentence)[0]
        result["entities"] = self.mapper.mapped_entities(sentence) if self.mapper else []
        return result

    def analyze_many(self, sentences: list[str]) -> list[dict]:
        return [self.analyze(s) for s in sentences]
