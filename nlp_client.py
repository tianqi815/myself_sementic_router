import json
from dataclasses import dataclass
from typing import Any, Optional
from urllib import error, parse, request

from config import NLPChannelConfig


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, float(value)))


@dataclass
class NLPPrediction:
    intent: Optional[str]
    confidence: float
    raw: dict[str, Any]
    error: Optional[str] = None


class NLPIntentClient:
    """NLP 通道客户端，读取 /intent 返回并标准化。"""

    def __init__(self, config: Optional[NLPChannelConfig] = None):
        self.config = config or NLPChannelConfig()

    def _build_url(self, text: str) -> str:
        base = self.config.base_url.rstrip("/")
        endpoint = self.config.endpoint
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
        query = parse.urlencode({"text": text})
        return f"{base}{endpoint}?{query}"

    def _request_get(self, text: str) -> dict[str, Any]:
        url = self._build_url(text)
        req = request.Request(url=url, method="GET")
        with request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = resp.read().decode("utf-8")
        return json.loads(data)

    def _request_post(self, text: str) -> dict[str, Any]:
        base = self.config.base_url.rstrip("/")
        endpoint = self.config.endpoint
        if not endpoint.startswith("/"):
            endpoint = f"/{endpoint}"
        url = f"{base}{endpoint}"
        payload = json.dumps({"text": text}).encode("utf-8")
        req = request.Request(
            url=url,
            data=payload,
            method="POST",
            headers={"Content-Type": "application/json"},
        )
        with request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
            data = resp.read().decode("utf-8")
        return json.loads(data)

    def predict(self, text: str) -> NLPPrediction:
        method = self.config.method.strip().upper()
        try:
            if method == "POST":
                raw = self._request_post(text)
            else:
                raw = self._request_get(text)

            intent = raw.get("intent")
            confidence = _clamp01(raw.get("confidence", 0.0))
            return NLPPrediction(
                intent=str(intent) if intent is not None else None,
                confidence=confidence,
                raw=raw,
            )
        except (TimeoutError, error.HTTPError, error.URLError, json.JSONDecodeError) as exc:
            return NLPPrediction(
                intent=None,
                confidence=0.0,
                raw={},
                error=f"nlp_channel_error: {exc}",
            )
