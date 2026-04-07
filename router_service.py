from copy import deepcopy
from threading import Lock
import time
from typing import Dict, List, Optional

from config import FusionConfig, RuntimeConfig
from embedding_channel import (
    EmbeddingIntentChannel,
    EmbeddingPrediction,
)
from fusion import DualChannelFusion
from nlp_client import NLPIntentClient
from routes_store import (
    load_routes_file,
    merge_routes,
    normalize_routes,
    parse_routes_csv_bytes,
    parse_routes_xlsx_bytes,
    routes_counts,
    routes_to_csv,
    routes_to_xlsx_bytes,
    save_routes_file,
    template_xlsx_bytes,
)


class DualChannelSemanticRouter:
    """统一对外入口：聚合 NLP + embedding + 融合结果。"""

    def __init__(self, config: Optional[RuntimeConfig] = None):
        self.config = config or RuntimeConfig()
        self.routes_source = "default"
        self.routes_file_path = self.config.embedding.routes_file_path
        self.routes_file_mtime: Optional[float] = None
        self.embedding_init_error: Optional[str] = None
        self.embedding_channel: Optional[EmbeddingIntentChannel] = None
        self._embedding_init_lock = Lock()
        self._last_embedding_init_attempt_ts = 0.0
        self._bootstrap_routes_source()
        self.nlp_client = NLPIntentClient(self.config.nlp)
        self.fusion = DualChannelFusion(
            labels=self.config.intent_labels,
            config=self.config.fusion,
        )

    def _bootstrap_routes_source(self) -> None:
        loaded_routes, mtime = load_routes_file(self.routes_file_path)
        if loaded_routes is not None:
            self.config.embedding.route_utterances = deepcopy(loaded_routes)
            self.routes_source = "routes_file"
            self.routes_file_mtime = mtime
            return
        normalized_defaults = normalize_routes(self.config.embedding.route_utterances)
        self.config.embedding.route_utterances = deepcopy(normalized_defaults)
        self.routes_file_mtime = save_routes_file(
            self.routes_file_path, self.config.embedding.route_utterances
        )
        self.routes_source = "default_seeded_to_routes_file"

    def _persist_routes_file(self, routes: Dict[str, List[str]]) -> None:
        normalized_routes = normalize_routes(routes)
        self.routes_file_mtime = save_routes_file(self.routes_file_path, normalized_routes)
        self.routes_source = "routes_file"
        self.config.embedding.route_utterances = deepcopy(normalized_routes)

    def _try_init_embedding(self, force: bool = False) -> None:
        if self.embedding_channel is not None:
            return
        now = time.time()
        cooldown = self.config.embedding.init_retry_cooldown_seconds
        if (not force) and (now - self._last_embedding_init_attempt_ts < cooldown):
            return
        with self._embedding_init_lock:
            if self.embedding_channel is not None:
                return
            # double-check cooldown inside lock
            now = time.time()
            if (not force) and (now - self._last_embedding_init_attempt_ts < cooldown):
                return
            self._last_embedding_init_attempt_ts = now
            try:
                self.embedding_channel = EmbeddingIntentChannel(self.config.embedding)
                self.embedding_init_error = None
            except Exception as exc:  # pragma: no cover - 启动/运行时容错
                self.embedding_init_error = f"embedding_init_error: {exc}"

    def predict(self, text: str) -> Dict:
        nlp_pred = self.nlp_client.predict(text)
        # 延迟加载 embedding，避免服务启动时阻塞很久
        self._try_init_embedding(force=False)
        if self.embedding_channel is not None:
            emb_pred = self.embedding_channel.predict(text)
        else:
            emb_pred = EmbeddingPrediction(
                intent=None,
                confidence=0.0,
                top_candidates=[],
                error=self.embedding_init_error or "embedding_channel_not_initialized",
            )
        fused = self.fusion.fuse(nlp_pred, emb_pred)
        return {
            "text": text,
            "final_intent": fused.final_intent,
            "final_confidence": fused.final_confidence,
            "nlp": {
                "intent": nlp_pred.intent,
                "confidence": nlp_pred.confidence,
                "error": nlp_pred.error,
                "raw": nlp_pred.raw,
            },
            "embedding": {
                "intent": emb_pred.intent,
                "confidence": emb_pred.confidence,
                "top_candidates": emb_pred.top_candidates,
                "error": emb_pred.error,
            },
            "debug": {
                "per_intent_scores": fused.per_intent_scores,
                "reason": fused.reason,
                "needs_review": fused.needs_review,
            },
        }

    def batch_predict(self, texts: List[str]) -> List[Dict]:
        return [self.predict(text) for text in texts]

    # ------------------- 调参 Hook（第二阶段可复用） -------------------
    def update_embedding_routes(self, utterance_map: Dict[str, List[str]]) -> None:
        self.replace_embedding_routes(utterance_map)

    def update_fusion_config(self, fusion_config: FusionConfig) -> None:
        self.config.fusion = fusion_config
        self.fusion = DualChannelFusion(
            labels=self.config.intent_labels,
            config=self.config.fusion,
        )

    def set_fusion_weights(self, nlp_weight: float, embedding_weight: float) -> None:
        self.config.fusion.nlp_weight = nlp_weight
        self.config.fusion.embedding_weight = embedding_weight
        self.update_fusion_config(self.config.fusion)

    def set_conflict_margin(self, margin: float) -> None:
        self.config.fusion.conflict_margin = margin
        self.update_fusion_config(self.config.fusion)

    def set_fallback_intent(self, intent: str) -> None:
        self.config.fusion.fallback_intent = intent
        self.update_fusion_config(self.config.fusion)

    def set_embedding_threshold(self, threshold: float) -> None:
        self._try_init_embedding(force=True)
        if self.embedding_channel is None:
            raise RuntimeError(self.embedding_init_error or "embedding channel unavailable")
        self.config.embedding.score_threshold = threshold
        self.embedding_channel.router.set_threshold(threshold=threshold)

    def get_embedding_routes(self) -> Dict[str, List[str]]:
        return deepcopy(self.config.embedding.route_utterances)

    def replace_embedding_routes(self, utterance_map: Dict[str, List[str]]) -> None:
        normalized_routes = normalize_routes(utterance_map)
        self._persist_routes_file(normalized_routes)
        self._try_init_embedding(force=True)
        if self.embedding_channel is None:
            raise RuntimeError(self.embedding_init_error or "embedding channel unavailable")
        self.embedding_channel.update_routes(self.config.embedding.route_utterances)

    def import_routes_csv(self, content: bytes, mode: str = "append") -> Dict[str, int | str]:
        incoming = parse_routes_csv_bytes(content)
        current = self.get_embedding_routes()
        merged = merge_routes(current, incoming, mode=mode)
        self.replace_embedding_routes(merged)
        intents, utterances = routes_counts(merged)
        return {
            "mode": mode,
            "imported_intent_count": len(incoming),
            "imported_utterance_count": sum(len(v) for v in incoming.values()),
            "total_intent_count": intents,
            "total_utterance_count": utterances,
        }

    def import_routes_xlsx(
        self, content: bytes, mode: str = "append"
    ) -> Dict[str, int | str]:
        incoming = parse_routes_xlsx_bytes(content)
        current = self.get_embedding_routes()
        merged = merge_routes(current, incoming, mode=mode)
        self.replace_embedding_routes(merged)
        intents, utterances = routes_counts(merged)
        return {
            "mode": mode,
            "imported_intent_count": len(incoming),
            "imported_utterance_count": sum(len(v) for v in incoming.values()),
            "total_intent_count": intents,
            "total_utterance_count": utterances,
        }

    def export_routes_csv(self) -> str:
        return routes_to_csv(self.get_embedding_routes())

    def template_routes_csv(self) -> str:
        return "intent,utterance\nproject monitoring,鋁窗安裝完成後需檢查哪些細節\n"

    def export_routes_xlsx(self) -> bytes:
        return routes_to_xlsx_bytes(self.get_embedding_routes())

    def template_routes_xlsx(self) -> bytes:
        return template_xlsx_bytes()

    def is_embedding_ready(self) -> bool:
        return self.embedding_channel is not None

    def get_embedding_index_info(self, force_init: bool = False) -> Dict:
        # 轻量尝试初始化，便于管理接口查看当前 index 状态
        self._try_init_embedding(force=force_init)
        configured_utterance_count = sum(
            len(v) for v in self.config.embedding.route_utterances.values()
        )
        file_routes, _ = load_routes_file(self.routes_file_path)
        file_intent_count = len(file_routes) if file_routes is not None else 0
        file_utterance_count = (
            sum(len(v) for v in file_routes.values()) if file_routes is not None else 0
        )
        backend = self.config.embedding.index_backend
        qdrant_config = {
            "url": self.config.embedding.qdrant_url,
            "index_name": self.config.embedding.qdrant_collection_name,
            "timeout": self.config.embedding.qdrant_timeout,
            "has_api_key": bool(self.config.embedding.qdrant_api_key),
        }
        if self.embedding_channel is None:
            return {
                "embedding_ready": False,
                "embedding_init_error": self.embedding_init_error,
                "index_debug": None,
                "index_backend": backend,
                "qdrant_config": qdrant_config,
                "routes_source": self.routes_source,
                "routes_file_path": self.routes_file_path,
                "routes_file_mtime": self.routes_file_mtime,
                "routes_file_exists": file_routes is not None,
                "routes_file_intent_count": file_intent_count,
                "routes_file_utterance_count": file_utterance_count,
                "configured_intent_count": len(self.config.embedding.route_utterances),
                "configured_utterance_count": configured_utterance_count,
            }
        index_debug = self.embedding_channel.get_index_debug_info()
        indexed_utterance_count = int(index_debug.get("indexed_utterance_count", 0))
        return {
            "embedding_ready": True,
            "embedding_init_error": None,
            "index_debug": index_debug,
            "index_backend": backend,
            "qdrant_config": qdrant_config,
            "routes_source": self.routes_source,
            "routes_file_path": self.routes_file_path,
            "routes_file_mtime": self.routes_file_mtime,
            "routes_file_exists": file_routes is not None,
            "routes_file_intent_count": file_intent_count,
            "routes_file_utterance_count": file_utterance_count,
            "configured_intent_count": len(self.config.embedding.route_utterances),
            "configured_utterance_count": configured_utterance_count,
            "file_config_consistent": file_utterance_count == configured_utterance_count,
            "count_consistent": indexed_utterance_count == configured_utterance_count,
        }

    def reload_embedding(self) -> Dict[str, Optional[str] | bool]:
        self.embedding_channel = None
        self._last_embedding_init_attempt_ts = 0.0
        self._try_init_embedding(force=True)
        return {
            "embedding_ready": self.is_embedding_ready(),
            "embedding_init_error": self.embedding_init_error,
        }
