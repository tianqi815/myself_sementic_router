import csv
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Dict, Iterable, List, Optional, Tuple


RoutesMap = Dict[str, List[str]]


def _dedupe_keep_order(items: Iterable[str]) -> List[str]:
    normalized = [str(item).strip() for item in items if str(item).strip()]
    return list(dict.fromkeys(normalized))


def normalize_routes(raw_routes: Dict[str, List[str]]) -> RoutesMap:
    if not isinstance(raw_routes, dict):
        raise ValueError("routes must be a dict[intent, utterances]")
    normalized: RoutesMap = {}
    for intent, utterances in raw_routes.items():
        intent_name = str(intent).strip()
        if not intent_name:
            continue
        if not isinstance(utterances, list):
            raise ValueError(f"intent '{intent_name}' utterances must be a list")
        cleaned = _dedupe_keep_order(utterances)
        if cleaned:
            normalized[intent_name] = cleaned
    if not normalized:
        raise ValueError("routes cannot be empty")
    return normalized


def routes_counts(routes: RoutesMap) -> Tuple[int, int]:
    return len(routes), sum(len(v) for v in routes.values())


def load_routes_file(path: str) -> Tuple[Optional[RoutesMap], Optional[float]]:
    file_path = Path(path)
    if not file_path.exists():
        return None, None
    payload = json.loads(file_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("routes file must contain a JSON object")
    if "utterances_by_intent" in payload:
        payload = payload["utterances_by_intent"]
    routes = normalize_routes(payload)
    return routes, file_path.stat().st_mtime


def save_routes_file(path: str, routes: RoutesMap) -> float:
    normalized = normalize_routes(routes)
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", delete=False, dir=file_path.parent, suffix=".tmp"
    ) as temp:
        json.dump(
            {"utterances_by_intent": normalized},
            temp,
            ensure_ascii=False,
            indent=2,
        )
        temp_path = Path(temp.name)
    temp_path.replace(file_path)
    return file_path.stat().st_mtime


def parse_routes_csv_bytes(content: bytes) -> RoutesMap:
    text = content.decode("utf-8-sig")
    reader = csv.DictReader(io.StringIO(text))
    headers = set(reader.fieldnames or [])
    required = {"intent", "utterance"}
    if not required.issubset(headers):
        raise ValueError("CSV must contain headers: intent,utterance")
    routes: RoutesMap = {}
    for idx, row in enumerate(reader, start=2):
        intent = (row.get("intent") or "").strip()
        utterance = (row.get("utterance") or "").strip()
        if not intent and not utterance:
            continue
        if not intent or not utterance:
            raise ValueError(
                f"CSV row {idx} invalid: both intent and utterance are required"
            )
        routes.setdefault(intent, []).append(utterance)
    return normalize_routes(routes)


def parse_routes_xlsx_bytes(content: bytes) -> RoutesMap:
    try:
        from openpyxl import load_workbook
    except ImportError as exc:
        raise ImportError(
            "XLSX import requires openpyxl. Install with: pip install openpyxl"
        ) from exc
    workbook = load_workbook(io.BytesIO(content), data_only=True)
    routes: RoutesMap = {}
    for sheet in workbook.worksheets:
        intent = (sheet.title or "").strip()
        if not intent:
            continue
        utterances: List[str] = []
        for row in sheet.iter_rows(min_row=1, values_only=True):
            first = row[0] if row else None
            if first is None:
                continue
            text = str(first).strip()
            if text:
                utterances.append(text)
        if utterances:
            routes[intent] = utterances
    return normalize_routes(routes)


def merge_routes(base: RoutesMap, incoming: RoutesMap, mode: str) -> RoutesMap:
    mode = mode.strip().lower()
    if mode not in {"append", "replace"}:
        raise ValueError("mode must be 'append' or 'replace'")
    if mode == "replace":
        merged = dict(base)
        for intent, utterances in incoming.items():
            merged[intent] = _dedupe_keep_order(utterances)
        return normalize_routes(merged)
    merged = dict(base)
    for intent, utterances in incoming.items():
        current = merged.get(intent, [])
        merged[intent] = _dedupe_keep_order([*current, *utterances])
    return normalize_routes(merged)


def routes_to_csv(routes: RoutesMap) -> str:
    output = io.StringIO()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["intent", "utterance"])
    for intent in sorted(routes.keys()):
        for utterance in routes[intent]:
            writer.writerow([intent, utterance])
    return output.getvalue()


def routes_to_xlsx_bytes(routes: RoutesMap) -> bytes:
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise ImportError(
            "XLSX export requires openpyxl. Install with: pip install openpyxl"
        ) from exc
    workbook = Workbook()
    default_sheet = workbook.active
    workbook.remove(default_sheet)
    for intent in sorted(routes.keys()):
        sheet = workbook.create_sheet(title=intent[:31])
        for utterance in routes[intent]:
            sheet.append([utterance])
    output = io.BytesIO()
    workbook.save(output)
    return output.getvalue()


def template_xlsx_bytes() -> bytes:
    template_routes: RoutesMap = {
        "project monitoring": ["鋁窗安裝完成後需檢查哪些細節"],
        "purchasing record summary": ["晉海會所籃球場實木地板穀起的時間線"],
        "general_response": ["帮我润色这段文字"],
    }
    return routes_to_xlsx_bytes(template_routes)

