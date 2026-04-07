from dataclasses import dataclass
import time
from typing import Any, Dict, List, Optional

from semantic_router import Route
from semantic_router.encoders import HuggingFaceEncoder
from semantic_router.index import BaseIndex, LocalIndex, QdrantIndex
from semantic_router.routers import SemanticRouter

from config import EmbeddingChannelConfig


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class EmbeddingPrediction:
    intent: Optional[str]
    confidence: float
    top_candidates: List[Dict[str, float | str]]
    error: Optional[str] = None


class EmbeddingIntentChannel:
    """Embedding 通道：使用 semantic-router 完成意图预测。"""

    def __init__(self, config: Optional[EmbeddingChannelConfig] = None):
        self.config = config or EmbeddingChannelConfig()
        self.index = self._create_index()
        self.index_created_at = time.time()
        self.router = self._build_router(self.config.route_utterances)

    def _create_index(self) -> BaseIndex:
        backend = self.config.index_backend.strip().lower()
        if backend == "qdrant":
            try:
                return QdrantIndex(
                    location=None,
                    url=self.config.qdrant_url,
                    index_name=self.config.qdrant_collection_name,
                    timeout=self.config.qdrant_timeout,
                    api_key=self.config.qdrant_api_key,
                )
            except ImportError as exc:
                raise ImportError(
                    "QdrantIndex 初始化失败：缺少 qdrant-client，请安装 "
                    "`pip install qdrant-client` 或 `pip install \"semantic-router[qdrant]\"`"
                ) from exc
        if backend == "local":
            return LocalIndex()
        raise ValueError(
            f"Unsupported index_backend: {self.config.index_backend}. Use 'qdrant' or 'local'."
        )

    def _build_router(self, utterance_map: Dict[str, List[str]]) -> SemanticRouter:
        routes = [
            Route(name=intent, utterances=utterances)
            for intent, utterances in utterance_map.items()
        ]
        encoder = HuggingFaceEncoder(
            name=self.config.model_name,
            score_threshold=self.config.score_threshold,
            tokenizer_kwargs=self.config.tokenizer_kwargs,
            model_kwargs=self.config.model_kwargs,
        )
        return SemanticRouter(
            encoder=encoder,
            routes=routes,
            index=self.index,
            top_k=self.config.top_k,
            aggregation=self.config.aggregation,
            auto_sync=self.config.auto_sync,
        )

    def update_routes(self, utterance_map: Dict[str, List[str]]) -> None:
        """热更新 route 样本并重建 router。"""
        self.config.route_utterances = utterance_map
        self.router = self._build_router(utterance_map)

    def get_index_debug_info(self) -> Dict[str, object]:
        describe = self.router.index.describe()
        describe_dict: Dict[str, Any]
        if hasattr(describe, "model_dump"):
            describe_dict = describe.model_dump()
        elif hasattr(describe, "dict"):
            describe_dict = describe.dict()
        else:
            describe_dict = {"raw": str(describe)}
        qdrant_info: Optional[Dict[str, Any]] = None
        if getattr(self.router.index, "type", "") == "qdrant":
            qdrant_info = {
                "url": getattr(self.router.index, "url", None),
                "index_name": getattr(self.router.index, "index_name", None),
                "timeout": getattr(self.router.index, "timeout", None),
                "has_api_key": bool(getattr(self.router.index, "api_key", None)),
            }
        return {
            "index_backend": self.config.index_backend,
            "index_type": getattr(self.router.index, "type", "unknown"),
            "index_ready": self.router.index.is_ready(),
            "index_created_at_ts": self.index_created_at,
            "index_stats": describe_dict,
            "indexed_utterance_count": len(self.router.index.get_utterances()),
            "qdrant": qdrant_info,
        }

    def predict(self, text: str) -> EmbeddingPrediction:
        try:
            result = self.router(text, limit=None)
            route_choices = result if isinstance(result, list) else [result]

            candidates: List[Dict[str, float | str]] = []
            for choice in route_choices:
                if choice.name is None:
                    continue
                score = _clamp01(choice.similarity_score or 0.0)
                candidates.append({"intent": choice.name, "confidence": score})

            candidates.sort(key=lambda x: float(x["confidence"]), reverse=True)
            candidates = candidates[: self.config.max_top_candidates]

            if not candidates:
                return EmbeddingPrediction(
                    intent=None,
                    confidence=0.0,
                    top_candidates=[],
                )

            top = candidates[0]
            return EmbeddingPrediction(
                intent=str(top["intent"]),
                confidence=float(top["confidence"]),
                top_candidates=candidates,
            )
        except Exception as exc:  # pragma: no cover - 用于线上兜底
            return EmbeddingPrediction(
                intent=None,
                confidence=0.0,
                top_candidates=[],
                error=f"embedding_channel_error: {exc}",
            )
