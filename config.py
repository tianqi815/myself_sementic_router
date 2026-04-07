from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_INTENT_LABELS: Tuple[str, ...] = (
    "general_response",
    "purchasing record summary",
    "project monitoring",
)


DEFAULT_ROUTE_UTTERANCES: Dict[str, List[str]] = {
    "project monitoring": [
        "鋁窗生產時出現瀝清油滲出導致角位發黃的問題，其解決方法是什么？",
        "鋁窗框邊唧膠起後泡的直接原因是什么？",
        "本次鋁窗膠層起泡案件，應汲取哪些核心教訓？",
        "木地板在工地及廠房測試的事項和標準列出來",
    ],
    "purchasing record summary": [
        "晉海會所籃球場實木地板穀起的時間線",
        "當初鋪設 Junckers Unobat 45 運動木地板時，是否完全按照丹麥原廠安裝規範施工？",
        "幾年前的地板安裝工程出現什麼問題，怎麼解決",
        "東涌東環 2B 座 地下大堂玻璃門工地巡查報告",
    ],
    "general_response": [
        "今天天气怎么样?",
        "红柿炒蛋怎么做",
        "北京是哪个省",
        "李白是哪个朝代",
        "请翻译这句话",
        "帮我润色这段文字",
    ],
}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL_PATH = BASE_DIR / "local_model" / "Qwen_embedding_model"
DEFAULT_ROUTES_FILE_PATH = BASE_DIR / "routes.json"


@dataclass
class EmbeddingChannelConfig:
    # 默认使用模块目录下的离线模型目录（需自行准备权重）
    model_name: str = str(DEFAULT_MODEL_PATH)
    routes_file_path: str = str(DEFAULT_ROUTES_FILE_PATH)
    index_backend: str = "qdrant"
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection_name: str = "myself-semantic-router-index-qwen1024"
    qdrant_timeout: int = 100
    qdrant_api_key: Optional[str] = None
    top_k: int = 5
    aggregation: str = "mean"
    auto_sync: str = "local"
    score_threshold: float = 0.3
    max_top_candidates: int = 3
    init_retry_cooldown_seconds: float = 30.0
    tokenizer_kwargs: Dict[str, Any] = field(
        default_factory=lambda: {"local_files_only": True}
    )
    model_kwargs: Dict[str, Any] = field(default_factory=lambda: {"local_files_only": True})
    route_utterances: Dict[str, List[str]] = field(
        default_factory=lambda: dict(DEFAULT_ROUTE_UTTERANCES)
    )


@dataclass
class NLPChannelConfig:
    base_url: str = "http://172.31.61.220:8001"
    endpoint: str = "/intent"
    method: str = "GET"
    timeout_seconds: float = 6.0


@dataclass
class FusionConfig:
    nlp_weight: float = 0.6
    embedding_weight: float = 0.4
    conflict_margin: float = 0.08
    fallback_intent: str = "general_response"
    agreement_bonus: float = 0.05


@dataclass
class RuntimeConfig:
    intent_labels: Tuple[str, ...] = DEFAULT_INTENT_LABELS
    embedding: EmbeddingChannelConfig = field(default_factory=EmbeddingChannelConfig)
    nlp: NLPChannelConfig = field(default_factory=NLPChannelConfig)
    fusion: FusionConfig = field(default_factory=FusionConfig)
