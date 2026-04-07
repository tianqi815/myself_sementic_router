from dataclasses import dataclass
from typing import Dict, Optional, Sequence

from config import FusionConfig
from embedding_channel import EmbeddingPrediction
from nlp_client import NLPPrediction


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class FusedPrediction:
    final_intent: str
    final_confidence: float
    per_intent_scores: Dict[str, float]
    reason: str
    needs_review: bool


class DualChannelFusion:
    """双通道融合器：组合 NLP 与 embedding 输出。"""

    def __init__(self, labels: Sequence[str], config: Optional[FusionConfig] = None):
        self.labels = tuple(labels)
        self.config = config or FusionConfig()

    def _init_scores(self) -> Dict[str, float]:
        return {label: 0.0 for label in self.labels}

    def fuse(self, nlp: NLPPrediction, emb: EmbeddingPrediction) -> FusedPrediction:
        scores = self._init_scores()

        nlp_intent = nlp.intent if nlp.intent in scores else None
        emb_intent = emb.intent if emb.intent in scores else None
        nlp_conf = _clamp01(nlp.confidence)
        emb_conf = _clamp01(emb.confidence)

        if nlp_intent:
            scores[nlp_intent] += self.config.nlp_weight * nlp_conf
        if emb_intent:
            scores[emb_intent] += self.config.embedding_weight * emb_conf
        if nlp_intent and emb_intent and nlp_intent == emb_intent:
            scores[nlp_intent] += self.config.agreement_bonus

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top_intent, top_score = ranked[0]
        second_intent, second_score = ranked[1] if len(ranked) > 1 else (None, 0.0)

        if top_score <= 0.0:
            return FusedPrediction(
                final_intent=self.config.fallback_intent,
                final_confidence=0.0,
                per_intent_scores={k: _clamp01(v) for k, v in scores.items()},
                reason="both_channels_empty_or_failed",
                needs_review=True,
            )

        same_label = nlp_intent is not None and nlp_intent == emb_intent
        margin = top_score - second_score
        if (not same_label) and second_intent is not None and margin < self.config.conflict_margin:
            return FusedPrediction(
                final_intent=self.config.fallback_intent,
                final_confidence=_clamp01(top_score),
                per_intent_scores={k: _clamp01(v) for k, v in scores.items()},
                reason="conflict_margin_too_small_fallback",
                needs_review=True,
            )

        reason = "channels_agree" if same_label else "weighted_fusion"
        return FusedPrediction(
            final_intent=top_intent,
            final_confidence=_clamp01(top_score),
            per_intent_scores={k: _clamp01(v) for k, v in scores.items()},
            reason=reason,
            needs_review=False,
        )
