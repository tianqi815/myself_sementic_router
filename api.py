from threading import RLock
from typing import Dict, List, Literal, Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import Response
from pydantic import BaseModel, Field

from config import RuntimeConfig
from router_service import DualChannelSemanticRouter


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1)


class BatchPredictRequest(BaseModel):
    texts: List[str] = Field(..., min_length=1)


class RoutesReplaceRequest(BaseModel):
    utterances_by_intent: Dict[str, List[str]]


class IntentUtteranceUpdateRequest(BaseModel):
    intent: str
    utterances: List[str] = Field(..., min_length=1)
    mode: Literal["replace", "append"] = "append"


def create_app(config: Optional[RuntimeConfig] = None) -> FastAPI:
    app = FastAPI(
        title="Dual Channel Semantic Router API",
        version="1.0.0",
        description="NLP + semantic-router embedding 双通道意图路由服务",
    )
    service = DualChannelSemanticRouter(config=config)
    lock = RLock()

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "embedding_ready": service.is_embedding_ready(),
            "embedding_init_error": service.embedding_init_error,
            "embedding_model": service.config.embedding.model_name,
            "index_backend": service.config.embedding.index_backend,
            "qdrant_url": service.config.embedding.qdrant_url,
            "qdrant_collection_name": service.config.embedding.qdrant_collection_name,
        }

    @app.post("/predict")
    def predict(payload: PredictRequest) -> dict:
        with lock:
            return service.predict(payload.text)

    @app.post("/predict/batch")
    def predict_batch(payload: BatchPredictRequest) -> dict:
        with lock:
            results = service.batch_predict(payload.texts)
        return {"count": len(results), "results": results}

    @app.get("/admin/routes")
    def get_routes() -> dict:
        with lock:
            routes = service.get_embedding_routes()
        return {"utterances_by_intent": routes}

    @app.post("/admin/routes/import/csv")
    async def import_routes_csv(
        file: UploadFile = File(...),
        mode: Literal["replace", "append"] = Form(default="append"),
    ) -> dict:
        if not file.filename:
            raise HTTPException(status_code=400, detail="file is required")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="uploaded file is empty")
        with lock:
            try:
                result = service.import_routes_csv(content=content, mode=mode)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "message": "routes_imported_from_csv",
            "filename": file.filename,
            **result,
        }

    @app.post("/admin/routes/import/xlsx")
    async def import_routes_xlsx(
        file: UploadFile = File(...),
        mode: Literal["replace", "append"] = Form(default="append"),
    ) -> dict:
        if not file.filename:
            raise HTTPException(status_code=400, detail="file is required")
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail="uploaded file is empty")
        with lock:
            try:
                result = service.import_routes_xlsx(content=content, mode=mode)
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except ImportError as exc:
                raise HTTPException(status_code=500, detail=str(exc)) from exc
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "message": "routes_imported_from_xlsx",
            "filename": file.filename,
            **result,
        }

    @app.get("/admin/routes/export/csv")
    def export_routes_csv() -> Response:
        with lock:
            csv_text = service.export_routes_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="routes_export.csv"',
            },
        )

    @app.get("/admin/routes/template/csv")
    def get_routes_template_csv() -> Response:
        with lock:
            csv_text = service.template_routes_csv()
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": 'attachment; filename="routes_template.csv"',
            },
        )

    @app.get("/admin/routes/export/xlsx")
    def export_routes_xlsx() -> Response:
        with lock:
            xlsx_content = service.export_routes_xlsx()
        return Response(
            content=xlsx_content,
            media_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition": 'attachment; filename="routes_export.xlsx"',
            },
        )

    @app.get("/admin/routes/template/xlsx")
    def get_routes_template_xlsx() -> Response:
        with lock:
            xlsx_content = service.template_routes_xlsx()
        return Response(
            content=xlsx_content,
            media_type=(
                "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
            ),
            headers={
                "Content-Disposition": 'attachment; filename="routes_template.xlsx"',
            },
        )

    @app.get("/admin/index")
    def get_index_info(force_init: bool = Query(default=False)) -> dict:
        with lock:
            return service.get_embedding_index_info(force_init=force_init)

    @app.put("/admin/routes")
    def replace_routes(payload: RoutesReplaceRequest) -> dict:
        new_routes = payload.utterances_by_intent
        if not new_routes:
            raise HTTPException(status_code=400, detail="utterances_by_intent cannot be empty")
        for intent, utterances in new_routes.items():
            if not utterances:
                raise HTTPException(
                    status_code=400,
                    detail=f"intent '{intent}' utterances cannot be empty",
                )
        with lock:
            try:
                service.replace_embedding_routes(new_routes)
                routes = service.get_embedding_routes()
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "message": "routes_replaced",
            "intents": list(routes.keys()),
            "total_utterances": sum(len(v) for v in routes.values()),
        }

    @app.patch("/admin/routes/intent")
    def update_single_intent(payload: IntentUtteranceUpdateRequest) -> dict:
        with lock:
            try:
                routes = service.get_embedding_routes()
                current = routes.get(payload.intent, [])
                if payload.mode == "replace":
                    merged = payload.utterances
                else:
                    merged = current + payload.utterances
                # 去重并保持顺序
                deduped = list(dict.fromkeys(merged))
                routes[payload.intent] = deduped
                service.replace_embedding_routes(routes)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "message": "intent_utterances_updated",
            "intent": payload.intent,
            "utterance_count": len(deduped),
            "mode": payload.mode,
        }

    @app.delete("/admin/routes/intent/{intent_name}")
    def delete_intent(intent_name: str) -> dict:
        with lock:
            try:
                routes = service.get_embedding_routes()
                if intent_name not in routes:
                    raise HTTPException(status_code=404, detail="intent not found")
                routes.pop(intent_name)
                if not routes:
                    raise HTTPException(status_code=400, detail="cannot delete all intents")
                service.replace_embedding_routes(routes)
            except RuntimeError as exc:
                raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"message": "intent_deleted", "intent": intent_name}

    @app.post("/admin/embedding/reload")
    def reload_embedding() -> dict:
        with lock:
            state = service.reload_embedding()
        return {
            "message": "embedding_reloaded",
            **state,
        }

    return app


app = create_app()
